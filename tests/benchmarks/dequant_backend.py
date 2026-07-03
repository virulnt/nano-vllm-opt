"""评测专用 INT8 KV backend：读侧先物化 FP16 KV，再走 FP16 attention，以隔离消费端融合的收益。它不进入正式配置面，只能由 benchmark 子进程显式注入。"""

import torch

from myvllm.engine.kv_backend import KVCacheStorage, QuantizedKVBackend, _has_storage
from myvllm.engine.kv_quant import KVQuantMode
from myvllm.utils.context import Context
from operators.kv_cache.triton import materialize_paged_quantized_kv
from operators.mini_flash_attention.triton.decode import paged_decode_triton
from operators.mini_flash_attention.triton.prefill import paged_prefill_triton, varlen_prefill_triton

_INT8_STORE_BACKEND = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD)


class DequantInt8KVBackend:
    """INT8 写入 + 「物化再算」读出。仅供 benchmark 注入。"""

    # 写侧与丙档逐字节一致：对照的是读侧，写侧不能有差异。
    _store = staticmethod(_INT8_STORE_BACKEND._store)

    def __init__(self):
        # 最近一次物化的临时张量字节数，供字节账对账读取。
        self.last_materialized_bytes = 0

    def _materialize(
        self,
        storage: KVCacheStorage,
        block_tables: torch.Tensor,
        out_dtype: torch.dtype,
    ):
        # 物化精度跟随 q：缩放页是 FP32，模型 dtype 只能由调用方给出。
        fp_k, fp_v, remapped = materialize_paged_quantized_kv(
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            block_tables,
            out_dtype,
        )
        self.last_materialized_bytes = fp_k.numel() * fp_k.element_size() * 2
        return fp_k, fp_v, remapped

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        if metadata.block_tables is None or not _has_storage(storage):
            # fresh prefill：K/V 全新且未量化，与丙档一样直接用 raw 高精度算。
            return varlen_prefill_triton(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                scale=softmax_scale,
            )
        fp_k, fp_v, remapped = self._materialize(storage, metadata.block_tables, q.dtype)
        return paged_prefill_triton(
            q,
            fp_k,
            fp_v,
            remapped,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            metadata.max_seqlen_q,
            scale=softmax_scale,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        fp_k, fp_v, remapped = self._materialize(storage, metadata.block_tables, q.dtype)
        return paged_decode_triton(q, fp_k, fp_v, remapped, metadata.context_lens, scale=softmax_scale)
