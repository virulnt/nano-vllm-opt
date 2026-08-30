"""CUDA graph capture/replay 与 persistent decode metadata 管理。"""

from __future__ import annotations

from pathlib import Path

import torch

from myvllm.engine.decode_metadata import DecodeMetadataBuffers, DecodeMetadataView
from myvllm.utils.context import reset_context, set_context


def tensor_identity(tensor: torch.Tensor) -> tuple:
    """返回决定 graph tensor 身份的内存与 layout 信息。"""
    return (
        tensor.data_ptr(),
        tensor.storage_offset(),
        tensor.dtype,
        str(tensor.device),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


HYBRID_DENSE_BUCKET_LIMIT = 32


class CUDAGraphManager:
    """管理模型 CUDA graph 的 capture、replay 与 metadata 生命周期。"""

    def __init__(
        self,
        config,
        model,
        block_size: int,
        buffers: DecodeMetadataBuffers | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.block_size = block_size
        self.buffers = buffers

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_bs: list[int] = []
        self.graph_pool = None
        # 持有 capture 输出，避免共享 graph pool 复用其 storage。
        self.outputs: dict[int, torch.Tensor] = {}
        # 强引用 capture 使用的 persistent metadata views。
        self.captured_refs: dict[
            int,
            dict[str, tuple[torch.Tensor, tuple]],
        ] = {}
        self.signature: tuple[str, ...] | None = None
        self._hybrid = False

    def bind_buffers(self, buffers: DecodeMetadataBuffers) -> None:
        """绑定 persistent metadata buffers。"""
        if self.graphs:
            raise RuntimeError("已捕获的 CUDA graph 引用旧 metadata 缓冲，换缓冲前必须先 destroy")
        self.buffers = buffers

    def current_signature(self) -> tuple[str, ...]:
        """返回影响 graph kernel 拓扑的配置签名。"""
        return (
            str(Path(self.config.model).resolve()),
            getattr(self.config, "kvcache_dtype", "fp16"),
            getattr(self.config, "attention_backend", "flash_attn"),
            getattr(self.config, "quantization", None),
            getattr(self.config, "w8a8_producer_fusion", True),
            getattr(
                self.config,
                "decode_qkv_preprocess_backend",
                "unfused",
            ),
            getattr(
                self.config,
                "w8a8_int8_gemm_backend",
                "triton",
            ),
            getattr(
                self.config,
                "w8a8_int8_producer_backend",
                "triton",
            ),
            getattr(
                self.config,
                "w8a8_fp8_producer_backend",
                "triton",
            ),
            getattr(
                self.config,
                "w8a8_fp8_gemm_backend",
                "triton_epilogue",
            ),
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            getattr(
                self.config,
                "gdn_decode_frontend_backend",
                "unfused",
            ),
            "gdn-decode-frontend-v1",
            getattr(
                self.config,
                "gdn_decode_core_backend",
                "fla",
            ),
            "gdn-decode-core-v2-packed-ba",
            "decode-metadata-persistent-v1",
        )

    @staticmethod
    def bucket_sizes(max_bs: int, hybrid: bool) -> list[int]:
        """返回需要 capture 的 batch buckets。"""
        sparse = {bs for bs in [1, 2, 4, 8] if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs}
        if hybrid:
            dense = range(
                1,
                min(max_bs, HYBRID_DENSE_BUCKET_LIMIT) + 1,
            )
            return sorted(set(dense) | sparse)
        return sorted(sparse)

    def can_replay(self, batch_size: int) -> bool:
        """判断当前 batch 是否可 replay。"""
        if batch_size > 512 or not self.graphs:
            return False
        if self.signature != self.current_signature():
            raise RuntimeError("CUDA graph 捕获签名已失配；必须销毁并按当前 backend 重新捕获")

        # Hybrid GDN state 不允许 padding 到更大的 bucket。
        if self._hybrid:
            return batch_size in self.graphs
        return any(bs >= batch_size for bs in self.graph_bs)

    def padded_batch_for(self, batch_size: int) -> int:
        """返回 replay 使用的 bucket size。"""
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
                f"GDN state pool 仍有 "
                f"{state_pool.capacity - state_pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )

        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size

        buffers = self.buffers
        if buffers.capacity < max_bs or buffers.max_num_blocks != max_num_blocks:
            raise RuntimeError(
                f"DecodeMetadataBuffers 容量 "
                f"{buffers.capacity}×{buffers.max_num_blocks} "
                f"与 capture 需要的 {max_bs}×{max_num_blocks} 不符"
            )
        if buffers.with_state_slots != (state_pool is not None):
            raise RuntimeError("DecodeMetadataBuffers 的 state_slots 标志与模型是否 hybrid 不一致")

        current = torch.cuda.current_device()
        if buffers.device.type != "cuda" or (buffers.device.index or 0) != current:
            raise RuntimeError(f"DecodeMetadataBuffers 在 {buffers.device}，capture 在 cuda:{current}")

        self._hybrid = state_pool is not None
        self.graph_bs = self.bucket_sizes(
            max_bs,
            self._hybrid,
        )

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            view = buffers.write_capture(bs)
            refs = self._capture_refs(view)
            self._set_context_from_view(view)

            try:
                self.model(
                    view.input_ids,
                    view.positions,
                )
                with torch.cuda.graph(
                    graph,
                    self.graph_pool,
                ):
                    outputs = self.model(
                        view.input_ids,
                        view.positions,
                    )

                if self.graph_pool is None:
                    self.graph_pool = graph.pool()

                self.graphs[bs] = graph
                self.captured_refs[bs] = refs
                self.outputs[bs] = outputs
                torch.cuda.synchronize()
            finally:
                reset_context()

        self.signature = self.current_signature()

    def _set_context_from_view(
        self,
        view: DecodeMetadataView,
    ) -> None:
        set_context(
            False,
            cu_seqlens_q=view.cu_seqlens_q,
            # Graph 拓扑固定，split-K 按模型最大长度 capture。
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=view.slot_mapping,
            context_lens=view.context_lens,
            block_tables=view.block_tables,
            query_lengths=(1,) * view.padded_batch,
            state_slots=view.state_slots,
        )

    def _capture_refs(
        self,
        view: DecodeMetadataView,
    ) -> dict[str, tuple[torch.Tensor, tuple]]:
        """记录并强引用 capture 使用的 metadata views。"""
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
            refs[name] = (
                tensor,
                tensor_identity(tensor),
            )

        return refs

    def verify_captured_refs(self, batch_size: int) -> None:
        """诊断 capture 后 metadata tensor 身份是否变化。"""
        refs = self.captured_refs[batch_size]
        device_tensors = self.buffers.device_tensors()

        for name, (tensor, identity) in refs.items():
            base = device_tensors[name]
            current = base[: tensor.shape[0]]
            if tensor_identity(tensor) != identity or tensor_identity(current) != identity:
                raise RuntimeError(
                    f"bucket {batch_size} 的 {name} 身份已变化：{identity} vs {tensor_identity(current)}"
                )

    def replay(
        self,
        view: DecodeMetadataView,
    ) -> torch.Tensor:
        """回放对应 bucket 的 decode graph。"""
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

        # Prefix/swap DMA 的 event 必须由调用方提前排到 compute stream。
        self.graphs[graph_bs].replay()
        return self.outputs[graph_bs][: view.batch]

    def destroy(self) -> None:
        """等待 replay 完成并释放 graph 相关资源。"""
        if self.graphs:
            torch.cuda.synchronize()

        self.graphs.clear()
        self.graph_bs.clear()
        self.graph_pool = None
        self.outputs.clear()
        self.captured_refs.clear()
        self.signature = None
        self._hybrid = False
