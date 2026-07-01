"""评测专用的「乙档」KV backend：先把 INT8 分页 KV 物化为 FP16，再走 FP16 注意力核。

存在的唯一理由是给融合 INT8 核（丙档）一个公平的引擎级对照：写侧完全相同
（复用 `QuantizedKVBackend._store` 的融合量化写入），只有读侧不同——乙档物化临时
FP16 KV，丙档在 kernel tile 内反量化。两档之差因此干净地归因于「消费端是否融合」。

**不进正式配置面**：`build_kv_backend` 不认识本类，只有 benchmark 子进程显式
`set_kv_backend(DequantInt8KVBackend())` 才会启用。主路径上没有对应开关，
避免留下逃生通道。
"""

import torch

from myvllm.engine.kv_backend import KVCacheStorage, QuantizedKVBackend, _has_storage
from myvllm.engine.kv_quant import KVQuantMode
from operators.mini_flash_attention.triton.decode import paged_decode_triton
from operators.kv_cache.triton import materialize_paged_quantized_kv
from operators.mini_flash_attention.triton.prefill import paged_prefill_triton, varlen_prefill_triton
from myvllm.utils.context import Context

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
