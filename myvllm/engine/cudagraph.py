"""CUDA graph 的捕获、重放及稳定输入的所有权。"""

from __future__ import annotations

from pathlib import Path

import torch

from myvllm.utils.context import get_context, reset_context, set_context


class CUDAGraphManager:
    """管理一个模型实例的 CUDA graph 生命周期。

    ``capture`` 只能在没有活跃 GDN state slot 时调用；它创建并持有 graph 所引用的
    所有 stable input。``replay`` 仅回填每步变化的 metadata，调用方负责先写入 Context。
    """

    def __init__(self, config, model, block_size: int) -> None:
        self.config = config
        self.model = model
        self.block_size = block_size
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_bs: list[int] = []
        self.graph_pool = None
        self.graph_vars: dict[str, torch.Tensor] = {}
        self.signature: tuple[str, ...] | None = None
        self._hybrid = False

    def current_signature(self) -> tuple[str, ...]:
        """返回决定捕获 kernel 拓扑的当前配置签名。"""
        return (
            str(Path(self.config.model).resolve()),
            getattr(self.config, "kvcache_dtype", "fp16"),
            getattr(self.config, "attention_backend", "flash_attn"),
            getattr(self.config, "quantization", None),
            getattr(self.config, "w8a8_producer_fusion", True),
            getattr(self.config, "decode_qkv_preprocess_backend", "unfused"),
            getattr(self.config, "w8a8_int8_gemm_backend", "triton"),
            getattr(self.config, "w8a8_int8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_gemm_backend", "auto_probe"),
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            getattr(self.config, "gdn_decode_frontend_backend", "unfused"),
            "gdn-decode-frontend-v1",
            getattr(self.config, "gdn_decode_core_backend", "fla"),
            "gdn-decode-core-v1",
        )

    def can_replay(self, batch_size: int) -> bool:
        """仅在已捕获且符合 hybrid exact-bucket 契约时允许 replay。

        GDN 会按 ``Context.state_slots`` 原地写 persistent state；回放较大 bucket 时的
        padding 行会用陈旧 slot 覆盖其他请求历史，因此 hybrid 禁止邻近 bucket 回放。
        """
        if batch_size > 512 or not self.graphs:
            return False
        if self.signature != self.current_signature():
            raise RuntimeError("CUDA graph 捕获签名已失配；必须销毁并按当前 backend 重新捕获")
        return batch_size in self.graphs if self._hybrid else any(bs >= batch_size for bs in self.graph_bs)

    @torch.inference_mode()
    def capture(self, state_pool) -> None:
        self.destroy()
        if state_pool is not None and state_pool.free_slots != state_pool.capacity:
            raise RuntimeError(
                f"GDN state pool 仍有 {state_pool.capacity - state_pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)  # (max_batch,)
        positions = torch.zeros(max_bs, dtype=torch.int64)  # (max_batch,)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)  # (max_batch,)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)  # (max_batch,)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)  # (max_batch, max_blocks)
        outputs = torch.zeros(max_bs, self.config.hf_config.hidden_size)  # (max_batch, hidden_size)
        # GDN decode 的 FLA kernel 在设备端读取 cu_seqlens_q；它和 state_slots 必须由 manager
        # 持有到 graph 销毁，不能让 reset_context() 后的临时张量地址留在已捕获图里。
        state_slots = torch.arange(max_bs, dtype=torch.int64, device=input_ids.device) if state_pool else None
        cu_seqlens_q = torch.arange(max_bs + 1, dtype=torch.int32, device=input_ids.device)
        self._hybrid = state_pool is not None
        self.graph_bs = sorted({bs for bs in [1, 2, 4, 8] if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs})
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                cu_seqlens_q=cu_seqlens_q[: bs + 1],
                # 图内 kernel 拓扑不能按每步 context_lens 改变，故按模型上限捕获 split-K。
                max_seqlen_k=self.config.max_model_len,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
                query_lengths=(1,) * bs,
                state_slots=state_slots[:bs] if state_slots is not None else None,
            )
            try:
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                with torch.cuda.graph(graph, self.graph_pool):
                    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[bs] = graph
                torch.cuda.synchronize()
            finally:
                reset_context()
        self.graph_vars = {
            "input_ids": input_ids,
            "positions": positions,
            "cu_seqlens_q": cu_seqlens_q,
            "slot_mapping": slot_mapping,
            "context_lens": context_lens,
            "block_tables": block_tables,
            "outputs": outputs,
            **({"state_slots": state_slots} if state_slots is not None else {}),
        }
        self.signature = self.current_signature()

    def replay(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """回放已捕获 batch 的 decode graph。

        外部 runtime dependency（hybrid prefix/swap restore 的 copy stream event）必须由
        调用方在当前 compute stream 上于本次 replay 之前排好；ordering 由 stream 保证，
        与 engine step 边界无关。manager 不认识 seq_id、host_slot 或 swap generation。
        """
        bs = input_ids.size(0)
        context = get_context()
        graph_bs = bs if self._hybrid else next(size for size in self.graph_bs if size >= bs)
        vars = self.graph_vars
        vars["input_ids"][:bs] = input_ids
        vars["positions"][:bs] = positions
        vars["slot_mapping"].fill_(-1)
        vars["slot_mapping"][:bs] = context.slot_mapping
        vars["context_lens"].zero_()
        vars["context_lens"][:bs] = context.context_lens
        vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
        if "state_slots" in vars:
            if context.state_slots is None or context.state_slots.numel() != bs:
                raise RuntimeError("CUDA graph GDN decode 需要与 batch 一一对应的 state_slots")
            vars["state_slots"][:bs] = context.state_slots
        self.graphs[graph_bs].replay()
        return vars["outputs"][:bs]

    def destroy(self) -> None:
        self.graphs.clear()
        self.graph_bs.clear()
        self.graph_pool = None
        self.graph_vars.clear()
        self.signature = None
        self._hybrid = False
