"""CUDA graph 的捕获、重放及 persistent decode metadata 的所有权。"""

from __future__ import annotations

from pathlib import Path

import torch

from myvllm.engine.decode_metadata import DecodeMetadataBuffers, DecodeMetadataView
from myvllm.utils.context import reset_context, set_context


def tensor_identity(tensor: torch.Tensor) -> tuple:
    """决定“graph 录下的就是这块内存”的全部要素：地址、offset、dtype、device、shape、stride。"""
    return (
        tensor.data_ptr(),
        tensor.storage_offset(),
        tensor.dtype,
        str(tensor.device),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


# hybrid exact-bucket 逐 batch 捕获的上限；见 ``CUDAGraphManager.bucket_sizes``。
HYBRID_DENSE_BUCKET_LIMIT = 32


class CUDAGraphManager:
    """管理一个模型实例的 CUDA graph 生命周期。

    graph 的全部 metadata 输入来自 ``DecodeMetadataBuffers`` 的 persistent device 缓冲：``capture``
    通过 ``write_capture`` 初始化、按 bucket 录下同一 ``data_ptr`` 的前缀视图，并把每字段的身份
    记进 ``captured_refs``；``replay`` 只核对视图的 owner / generation / bucket 与捕获签名，不再回填。
    ``capture`` 只能在没有活跃 GDN state slot 时调用。
    """

    def __init__(self, config, model, block_size: int, buffers: DecodeMetadataBuffers | None = None) -> None:
        self.config = config
        self.model = model
        self.block_size = block_size
        self.buffers = buffers
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_bs: list[int] = []
        self.graph_pool = None
        # 每个 bucket 的模型输出 Tensor：graph 私有 pool 里 capture 时分配的那块，持有它就固定了地址，
        # replay 后直接读，不再在图里多拷一次到共享缓冲。
        self.outputs: dict[int, torch.Tensor] = {}
        # 每个 bucket 的 {字段: (强引用 Tensor, identity 元组)}；graph 销毁前必须一直持有。
        self.captured_refs: dict[int, dict[str, tuple[torch.Tensor, tuple]]] = {}
        self.signature: tuple[str, ...] | None = None
        self._hybrid = False

    def bind_buffers(self, buffers: DecodeMetadataBuffers) -> None:
        """绑定 persistent metadata 缓冲；已捕获的图引用的是旧缓冲地址，必须先销毁。"""
        if self.graphs:
            raise RuntimeError("已捕获的 CUDA graph 引用旧 metadata 缓冲，换缓冲前必须先 destroy")
        self.buffers = buffers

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
            getattr(self.config, "w8a8_fp8_gemm_backend", "triton_epilogue"),
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            getattr(self.config, "gdn_decode_frontend_backend", "unfused"),
            "gdn-decode-frontend-v1",
            getattr(self.config, "gdn_decode_core_backend", "fla"),
            "gdn-decode-core-v2-packed-ba",
            "decode-metadata-persistent-v1",
        )

    @staticmethod
    def bucket_sizes(max_bs: int, hybrid: bool) -> list[int]:
        """本次 capture 的 batch bucket。

        非 hybrid 允许向上 padding，稀疏桶（1/2/4/8 + 16 的倍数）够用。hybrid 只回放 exact bucket
        （padding 行会用陈旧 slot 改写别的请求的 GDN state），落在桶外的 batch 每一步都退回 eager：
        Qwen3.5-4B FP8 上 B=3 eager 17.5 ms vs graph 13.9 ms，B=5–7 同样差 15–20%。故 hybrid 在
        ``HYBRID_DENSE_BUCKET_LIMIT`` 以内逐个 batch 捕获；每张图约 12 MiB driver 显存、45 ms
        capture（4070 SUPER 实测），上限之上仍按 16 的倍数稀疏捕获，避免 max_num_seqs 很大时把
        KV 之外的显存余量吃光。
        """
        sparse = {bs for bs in [1, 2, 4, 8] if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs}
        if hybrid:
            return sorted(set(range(1, min(max_bs, HYBRID_DENSE_BUCKET_LIMIT) + 1)) | sparse)
        return sorted(sparse)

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

    def padded_batch_for(self, batch_size: int) -> int:
        """本步 replay 时 metadata 视图的行数：hybrid 精确 bucket，否则最小的不小于 batch 的 bucket。"""
        if self._hybrid:
            return batch_size
        return next(size for size in self.graph_bs if size >= batch_size)

    @torch.inference_mode()
    def capture(self, state_pool) -> None:
        self.destroy()
        if self.buffers is None:
            raise RuntimeError("CUDA graph capture 需要先绑定 DecodeMetadataBuffers")
        if state_pool is not None and state_pool.free_slots != state_pool.capacity:
            raise RuntimeError(
                f"GDN state pool 仍有 {state_pool.capacity - state_pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size
        buffers = self.buffers
        if buffers.capacity < max_bs or buffers.max_num_blocks != max_num_blocks:
            raise RuntimeError(
                f"DecodeMetadataBuffers 容量 {buffers.capacity}×{buffers.max_num_blocks} 与 capture 需要的 "
                f"{max_bs}×{max_num_blocks} 不符"
            )
        if buffers.with_state_slots != (state_pool is not None):
            raise RuntimeError("DecodeMetadataBuffers 的 state_slots 标志与模型是否 hybrid 不一致")
        current = torch.cuda.current_device()
        if buffers.device.type != "cuda" or (buffers.device.index or 0) != current:
            raise RuntimeError(f"DecodeMetadataBuffers 在 {buffers.device}，capture 在 cuda:{current}")
        self._hybrid = state_pool is not None
        self.graph_bs = self.bucket_sizes(max_bs, self._hybrid)
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            view = buffers.write_capture(bs)
            refs = self._capture_refs(view)
            self._set_context_from_view(view)
            try:
                self.model(view.input_ids, view.positions)
                with torch.cuda.graph(graph, self.graph_pool):
                    outputs = self.model(view.input_ids, view.positions)
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[bs] = graph
                self.captured_refs[bs] = refs
                # 共享 pool 下后续 capture 会复用本次 capture 里已释放的块；输出块被这里持有着就不会被
                # 复用，replay 后按 bucket 直接读它。
                self.outputs[bs] = outputs
                torch.cuda.synchronize()
            finally:
                reset_context()
        self.signature = self.current_signature()

    def _set_context_from_view(self, view: DecodeMetadataView) -> None:
        set_context(
            False,
            cu_seqlens_q=view.cu_seqlens_q,
            # 图内 kernel 拓扑不能按每步 context_lens 改变，故按模型上限捕获 split-K。
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=view.slot_mapping,
            context_lens=view.context_lens,
            block_tables=view.block_tables,
            query_lengths=(1,) * view.padded_batch,
            state_slots=view.state_slots,
        )

    def _capture_refs(self, view: DecodeMetadataView) -> dict[str, tuple[torch.Tensor, tuple]]:
        """capture 期完整身份：视图每字段与缓冲当前 device Tensor 逐项相等，并强引用到图销毁。"""
        fields = {
            "input_ids": view.input_ids,
            "positions": view.positions,
            "slot_mapping": view.slot_mapping,
            "context_lens": view.context_lens,
            "block_tables": view.block_tables,
            "cu_seqlens_q": view.cu_seqlens_q,
        }
        if view.state_slots is not None:
            fields["state_slots"] = view.state_slots
        device_tensors = self.buffers.device_tensors()
        refs = {}
        for name, tensor in fields.items():
            base = device_tensors[name]
            if tensor.data_ptr() != base.data_ptr() or tensor.dtype != base.dtype or tensor.device != base.device:
                raise RuntimeError(f"capture 视图字段 {name} 不是 DecodeMetadataBuffers 的前缀视图")
            refs[name] = (tensor, tensor_identity(tensor))
        return refs

    def verify_captured_refs(self, batch_size: int) -> None:
        """单测 / 诊断用的完整身份复核：捕获记录的每字段仍与缓冲当前张量逐项相等。"""
        refs = self.captured_refs[batch_size]
        device_tensors = self.buffers.device_tensors()
        for name, (tensor, identity) in refs.items():
            base = device_tensors[name]
            current = base[: tensor.shape[0]]
            if tensor_identity(tensor) != identity or tensor_identity(current) != identity:
                raise RuntimeError(f"bucket {batch_size} 的 {name} 身份已变化: {identity} vs {tensor_identity(current)}")

    def replay(self, view: DecodeMetadataView) -> torch.Tensor:
        """回放 ``view.padded_batch`` 对应 bucket 的 decode graph；metadata 已在 device 缓冲里，不回填。

        生产 replay 只查 owner / generation / bucket / 签名，并断言 captured_refs 仍被持有；
        buffer 由 manager 自己拥有，不必每 token 重新证明 data_ptr。外部 runtime dependency
        （hybrid prefix/swap restore 的 copy stream event）必须由调用方在当前 compute stream 上于
        本次 replay 之前排好。
        """
        if self.buffers is None or view.owner != id(self.buffers):
            raise RuntimeError("decode metadata 视图不属于本 manager 持有的 DecodeMetadataBuffers")
        if view.generation != self.buffers.generation:
            raise RuntimeError(
                f"decode metadata 视图已过期：generation {view.generation} != 最新 {self.buffers.generation}"
            )
        if self.signature != self.current_signature():
            raise RuntimeError("CUDA graph 捕获签名已失配；必须销毁并按当前 backend 重新捕获")
        graph_bs = view.padded_batch
        if graph_bs not in self.graphs or graph_bs not in self.captured_refs:
            raise RuntimeError(f"没有为 padded_batch={graph_bs} 捕获的 CUDA graph")
        if self._hybrid and (view.state_slots is None or view.batch != view.padded_batch):
            raise RuntimeError("CUDA graph GDN decode 需要与 batch 一一对应的 state_slots，且只回放 exact bucket")
        self.graphs[graph_bs].replay()
        return self.outputs[graph_bs][: view.batch]

    def destroy(self) -> None:
        """先让在途 replay 完成，再销毁图、pool、输出与 captured refs；缓冲本身由 runner 关闭。"""
        if self.graphs:
            torch.cuda.synchronize()
        self.graphs.clear()
        self.graph_bs.clear()
        self.graph_pool = None
        self.outputs.clear()
        self.captured_refs.clear()
        self.signature = None
        self._hybrid = False
