"""单次 Attention 调用的 KV 写入与 attention backend。"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import torch

from myvllm.engine.kv.quant import KVQuantMode, get_kv_quant_mode
from myvllm.utils.context import Context, PrefillGroup
from operators.attention.pytorch import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    varlen_attention_ref,
)
from operators.kv.pytorch import scatter_int8_reference
from operators.kv_scoring.pytorch import accumulate_scores

# flash-attn 2 的 paged KV 要求页大小是 256 的倍数（第三方约束）。
FLASH_ATTN_PAGE_SIZE = 256


def flash_prefill_workspace_tokens(max_model_len: int) -> int:
    """flash-attn 分页 prefill 单次调用的临时页上限（token）：恰好容下一条满长序列。

    runner 按这个上限把分页行切段，运行时规划器按它预留显存；两处必须用同一个值。
    """
    return -(-max_model_len // FLASH_ATTN_PAGE_SIZE) * FLASH_ATTN_PAGE_SIZE


def store_kvcache(k, v, slot_mapping, k_cache, v_cache):
    """延迟导入 Triton KV store。"""
    from operators.kv.triton import store_kvcache as impl

    # Triton 参数顺序与 engine 接口不同。
    return impl(k, v, k_cache, v_cache, slot_mapping)


def store_kvcache_score_triton(k, v, slot_mapping, k_cache, score_sum, *, layer_id):
    from operators.kv_scoring.triton import store_fp16_score as impl

    return impl(
        k,
        v,
        slot_mapping,
        k_cache,
        score_sum,
        layer_id=layer_id,
    )


def store_kvcache_score_cuda(k, v, slot_mapping, k_cache, score_sum, *, layer_id):
    from operators.kv_scoring.cuda import store_fp16_score as impl

    return impl(
        k,
        v,
        slot_mapping,
        k_cache,
        score_sum,
        layer_id=layer_id,
    )


def varlen_prefill_triton(q, k, v, metadata, softmax_scale):
    from operators.attention.triton.prefill import varlen_prefill_triton as impl

    return impl(
        q,
        k,
        v,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        metadata.max_seqlen_q,
        scale=softmax_scale,
    )


def varlen_prefill_cuda(q, k, v, metadata, softmax_scale, block_table=None):
    from operators.attention.cuda import flash_attn_varlen_func_cuda as impl

    return impl(
        q,
        k,
        v,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        metadata.max_seqlen_q,
        metadata.max_seqlen_k,
        causal=True,
        softmax_scale=softmax_scale,
        block_table=block_table,
    )


def varlen_prefill_flash(q, k, v, metadata, softmax_scale, block_table=None):
    return _import_flash_attn().flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=metadata.max_seqlen_q,
        cu_seqlens_q=metadata.cu_seqlens_q,
        max_seqlen_k=metadata.max_seqlen_k,
        cu_seqlens_k=metadata.cu_seqlens_k,
        softmax_scale=softmax_scale,
        causal=True,
        block_table=block_table,
    )


def paged_prefill_triton(q, storage, metadata, softmax_scale):
    from operators.attention.triton.prefill import paged_prefill_triton as impl

    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        metadata.block_tables,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        metadata.max_seqlen_q,
        scale=softmax_scale,
    )


def paged_prefill_cuda(q, storage, metadata, softmax_scale):
    return varlen_prefill_cuda(
        q,
        storage.k_cache,
        storage.v_cache,
        metadata,
        softmax_scale,
        metadata.block_tables,
    )


def paged_prefill_flash(q, storage, metadata, softmax_scale):
    return varlen_prefill_flash(
        q,
        storage.k_cache,
        storage.v_cache,
        metadata,
        softmax_scale,
        metadata.block_tables,
    )


def paged_decode_triton(q, storage, metadata, softmax_scale):
    from operators.attention.triton.decode import paged_decode_triton as impl

    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        metadata.block_tables,
        metadata.context_lens,
        scale=softmax_scale,
    )


def paged_decode_cuda(q, storage, metadata, softmax_scale):
    from operators.attention.cuda import flash_attn_with_kvcache_cuda as impl

    return impl(
        q.unsqueeze(1),
        storage.k_cache,
        storage.v_cache,
        seqlens_k=metadata.context_lens,
        block_table=metadata.block_tables,
        causal=False,
        softmax_scale=softmax_scale,
    ).squeeze(1)


def paged_decode_flash(q, storage, metadata, softmax_scale):
    return _import_flash_attn().flash_attn_with_kvcache(
        q.unsqueeze(1),
        storage.k_cache,
        storage.v_cache,
        cache_seqlens=metadata.context_lens,
        block_table=metadata.block_tables,
        softmax_scale=softmax_scale,
        causal=True,
    )


def paged_prefill_quantized_triton(q, storage, metadata, softmax_scale):
    from operators.attention.triton.prefill import (
        paged_prefill_quantized_triton as impl,
    )

    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
        metadata.block_tables,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        metadata.max_seqlen_q,
        scale=softmax_scale,
    )


def paged_prefill_quantized_cuda(q, storage, metadata, softmax_scale):
    from operators.attention.cuda import paged_prefill_quantized_cuda as impl

    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
        metadata.block_tables,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        softmax_scale=softmax_scale,
    )


def _flash_prefill_chunk(q, storage, chunk, softmax_scale):
    """执行一个 `FlashPrefillChunk`：物化本段紧凑页，再对本段 query 行调用 flash-attn。"""
    from operators.kv.cuda import materialize_quantized

    k, v, _ = materialize_quantized(
        storage.k_cache, storage.v_cache, storage.k_scale_cache, storage.v_scale_cache, chunk.block_table, q.dtype
    )
    # 每行已补齐到整页，所以 [num_blocks, block, ...] 可以原样重解释为 256-token 页。
    pages = k.size(0) * k.size(1) // FLASH_ATTN_PAGE_SIZE
    k = k.view(pages, FLASH_ATTN_PAGE_SIZE, *k.shape[2:])
    v = v.view(pages, FLASH_ATTN_PAGE_SIZE, *v.shape[2:])
    return _import_flash_attn().flash_attn_varlen_func(
        q[chunk.query_start : chunk.query_end],
        k,
        v,
        max_seqlen_q=chunk.max_seqlen_q,
        cu_seqlens_q=chunk.cu_seqlens_q,
        max_seqlen_k=chunk.max_seqlen_k,
        cu_seqlens_k=chunk.cu_seqlens_k,
        softmax_scale=softmax_scale,
        causal=True,
        block_table=chunk.page_table,
    )


def paged_prefill_quantized_flash(q, storage, metadata, softmax_scale):
    """prefix 命中 / 分块 prefill：8-bit 页反量化成 q.dtype 的 256-token 临时页，再走 flash-attn。

    ``materialize_quantized`` 按 block table 逐行输出 ``[rows * max_blocks, block, kv_heads, dim]``，
    每行的逻辑 block 连续排布；把列数补齐到 256-token 的整数倍后，同一段内存可以原样重解释为
    256-token 页，新页表就是逐行递增的连续编号，不需要读回 device 上的序列长度。补齐列填 -1，
    materialize 把它映射到物理页 0，读到的内容落在 cu_seqlens_k 之外，被 causal/长度掩掉。

    反量化与原 CUDA kernel 同口径（payload × FP32 scale 舍入到模型 dtype 后进 MMA），只有
    attention 累加次序不同，因此两条路径不逐位一致。

    runner 给出 ``flash_chunks`` 时按段执行：每段各行只物化自己的页，临时页不超过
    `flash_prefill_workspace_tokens`，运行时规划器为它预留了显存。没有分段的调用方（投机验证
    的 CUDA graph 需要静态形状）走下面的补齐布局：临时页为
    ``rows × ceil(max_blocks·block / 256) × 256 × kv_heads × dim × 2（K/V）`` 个元素，随批内最长行
    与行数一起增长，不在规划器预留之内。
    """
    from operators.kv.cuda import materialize_quantized

    chunks = getattr(metadata, "flash_chunks", None)
    if chunks:
        return torch.cat([_flash_prefill_chunk(q, storage, chunk, softmax_scale) for chunk in chunks], dim=0)

    table = metadata.block_tables
    block_size = storage.k_cache.size(1)
    if FLASH_ATTN_PAGE_SIZE % block_size == 0:
        blocks_per_page = FLASH_ATTN_PAGE_SIZE // block_size
        pad = (-table.size(1)) % blocks_per_page
        if pad:
            table = torch.nn.functional.pad(table, (0, pad), value=-1)
        page_size = FLASH_ATTN_PAGE_SIZE
    else:
        # block 本身是 256 的倍数时，一个 cache block 就是一个合法的 flash-attn 页。
        page_size = block_size
    k, v, _ = materialize_quantized(
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
        table.contiguous(),
        q.dtype,
    )
    rows = table.size(0)
    pages_per_row = table.size(1) * block_size // page_size
    k = k.view(rows * pages_per_row, page_size, *k.shape[2:])
    v = v.view(rows * pages_per_row, page_size, *v.shape[2:])
    page_table = torch.arange(rows * pages_per_row, dtype=torch.int32, device=q.device).view(rows, pages_per_row)
    return _import_flash_attn().flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=metadata.max_seqlen_q,
        cu_seqlens_q=metadata.cu_seqlens_q,
        max_seqlen_k=metadata.max_seqlen_k,
        cu_seqlens_k=metadata.cu_seqlens_k,
        softmax_scale=softmax_scale,
        causal=True,
        block_table=page_table,
    )


def paged_decode_quantized(q, storage, metadata, softmax_scale):
    from operators.attention.triton.paged_decode_quantized import (
        paged_decode_quantized as impl,
    )

    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
        metadata.block_tables,
        metadata.context_lens,
        scale=softmax_scale,
        max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
    )


def _paged_decode_quantized_cuda(impl, q, storage, metadata, softmax_scale):
    return impl(
        q,
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
        metadata.block_tables,
        metadata.context_lens,
        softmax_scale=softmax_scale,
        max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
    )


def paged_decode_quantized_cuda(q, storage, metadata, softmax_scale):
    from operators.attention.cuda.kernel import (
        paged_decode_quantized_cuda_auto,
    )

    return _paged_decode_quantized_cuda(
        paged_decode_quantized_cuda_auto,
        q,
        storage,
        metadata,
        softmax_scale,
    )


def paged_decode_quantized_fp8_cuda(q, storage, metadata, softmax_scale):
    from operators.attention.cuda.kernel import (
        paged_decode_quantized_fp8_cuda_auto,
    )

    return _paged_decode_quantized_cuda(
        paged_decode_quantized_fp8_cuda_auto,
        q,
        storage,
        metadata,
        softmax_scale,
    )


@dataclass(slots=True)
class KVCacheStorage:
    """单层 KV cache 及可选 scale / score 页。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None
    score_sum: torch.Tensor | None = None
    layer_id: int = -1


class KVCacheBackend(Protocol):
    """KV 写入与 attention 读取接口。"""

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        """只读取已写入的 paged KV cache。"""
        ...

    def preprocess_and_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> torch.Tensor:
        """执行融合 decode 前处理并写入 KV。"""
        ...


def _import_flash_attn():
    """延迟导入 flash-attn 对照后端。"""
    try:
        import flash_attn
    except ImportError as error:
        raise ImportError("attention_backend='flash_attn' 需要安装 flash-attn") from error
    return flash_attn


class Fp16KVBackend:
    """FP16/BF16 KV backend。"""

    def __init__(self, attention_backend: str = "triton"):
        if attention_backend == "cuda":
            from operators.kv.cuda import store_fp16 as store_impl

            score_impl = store_kvcache_score_cuda
        else:
            store_impl = store_kvcache
            score_impl = store_kvcache_score_triton

        try:
            (
                self._fresh_prefill_impl,
                self._paged_prefill_impl,
                self._decode_impl,
            ) = {
                "triton": (
                    varlen_prefill_triton,
                    paged_prefill_triton,
                    paged_decode_triton,
                ),
                "cuda": (
                    varlen_prefill_cuda,
                    paged_prefill_cuda,
                    paged_decode_cuda,
                ),
                "flash_attn": (
                    varlen_prefill_flash,
                    paged_prefill_flash,
                    paged_decode_flash,
                ),
            }[attention_backend]
        except KeyError:
            raise ValueError(f"未知 attention_backend: {attention_backend!r}") from None

        self._store_impl = store_impl
        self._score_impl = score_impl
        self.attention_backend = attention_backend

    def preprocess_and_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> torch.Tensor:
        raise RuntimeError("融合 Qwen3 decode 前处理只支持量化 KV backend")

    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        if not _has_storage(storage):
            return

        self._store_impl(
            k,
            v,
            metadata.slot_mapping,
            storage.k_cache,
            storage.v_cache,
        )
        if storage.score_sum is not None:
            self._score_impl(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.score_sum,
                layer_id=storage.layer_id,
            )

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
        if metadata.block_tables is None:
            return self._fresh_prefill_impl(q, k, v, metadata, softmax_scale)
        return self._paged_prefill_impl(q, storage, metadata, softmax_scale)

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
        return self.decode_cached(q, storage, metadata, softmax_scale)

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        return self._decode_impl(q, storage, metadata, softmax_scale)


def _has_storage(storage: KVCacheStorage) -> bool:
    return bool(storage.k_cache.numel() and storage.v_cache.numel())


def _require_decode_metadata(metadata: Context) -> None:
    if getattr(metadata, "is_prefill", False):
        raise RuntimeError("decode_cached 只允许 decode metadata")


def _validated_prefill_groups(
    metadata: Context,
    num_query_rows: int,
) -> tuple[PrefillGroup, ...] | None:
    """校验 mixed-prefill 分组完整覆盖 query。"""
    groups = getattr(metadata, "prefill_groups", None)
    if not groups:
        return None

    expected_start = 0
    for group in groups:
        if group.query_start != expected_start or group.query_end <= group.query_start:
            raise ValueError(
                "prefill_groups 必须按顺序无空洞覆盖 query："
                f"期望 start={expected_start}，实际 "
                f"[{group.query_start}, {group.query_end})"
            )
        expected_start = group.query_end

    if expected_start != num_query_rows:
        raise ValueError(f"prefill_groups 只覆盖 {expected_start}/{num_query_rows} 个 query 行")
    return groups


def _require_int8_storage(
    storage: KVCacheStorage,
    payload_dtype: torch.dtype = torch.int8,
) -> None:
    if not _has_storage(storage):
        return
    if storage.k_cache.dtype != payload_dtype or storage.v_cache.dtype != payload_dtype:
        raise TypeError(f"8-bit backend 要求 K/V payload 为 {payload_dtype}")
    if storage.k_scale_cache is None or storage.v_scale_cache is None:
        raise ValueError("8-bit backend 要求 K/V 缩放页")

    expected_shape = tuple(storage.k_cache.shape[:-1])
    if tuple(storage.k_scale_cache.shape) != expected_shape or tuple(storage.v_scale_cache.shape) != expected_shape:
        raise ValueError("8-bit backend 要求缩放页 shape 为 payload.shape[:-1]")
    if storage.k_scale_cache.dtype != torch.float32 or storage.v_scale_cache.dtype != torch.float32:
        raise TypeError("8-bit backend 要求 K/V 缩放页为 float32")


class _GroupedPrefillBackend:
    """8-bit KV backend 共用流程：先全批写 cache，再按 prefill 分组读取。

    子类提供 ``_store``、``_prefill_attention`` 与 ``decode_cached``。
    """

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        groups = _validated_prefill_groups(metadata, q.size(0))
        self._store(k, v, storage, metadata)

        if groups is None:
            return self._prefill_attention(
                q,
                k,
                v,
                storage,
                metadata,
                softmax_scale,
            )

        return torch.cat(
            [
                self._prefill_attention(
                    q[group.query_start : group.query_end],
                    k[group.query_start : group.query_end],
                    v[group.query_start : group.query_end],
                    storage,
                    group,
                    softmax_scale,
                )
                for group in groups
            ],
            dim=0,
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
        return self.decode_cached(q, storage, metadata, softmax_scale)


class TorchReferenceKVBackend(_GroupedPrefillBackend):
    """PyTorch INT8 correctness reference backend。"""

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage)
        if not _has_storage(storage):
            return

        scatter_int8_reference(
            k,
            v,
            metadata.slot_mapping,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
        )
        if storage.score_sum is not None:
            accumulate_scores(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.score_sum,
                layer_id=storage.layer_id,
            )

    def preprocess_and_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> torch.Tensor:
        raise RuntimeError("融合 Qwen3 decode 前处理只支持原生量化 KV backend")

    @staticmethod
    def _prefill_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        if metadata.block_tables is None:
            return varlen_attention_ref(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                scale=softmax_scale,
            )

        return paged_prefill_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            scale=softmax_scale,
        )

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        _require_int8_storage(storage)
        return paged_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
        )


class QuantizedKVBackend(_GroupedPrefillBackend):
    """INT8/FP8 KV 写入与 attention backend 调度。"""

    _PAYLOAD_DTYPE = {
        KVQuantMode.INT8_PER_TOKEN_HEAD: torch.int8,
        KVQuantMode.FP8_PER_TOKEN_HEAD: torch.float8_e4m3fn,
    }

    def __init__(
        self,
        mode: KVQuantMode,
        attention_backend: str = "triton",
        prefill_backend: str = "native",
    ):
        if mode not in self._PAYLOAD_DTYPE:
            raise ValueError(f"QuantizedKVBackend 不支持的 KV 量化模式: {mode}")

        if attention_backend == "triton":
            from operators.kv.triton import (
                quantize_and_scatter_per_token_head as store_impl,
            )
            from operators.kv_scoring.triton import (
                quantize_and_scatter_per_token_head_with_score as scored_impl,
            )

            plan = (
                store_impl,
                varlen_prefill_triton,
                paged_prefill_quantized_triton,
                paged_decode_quantized,
            )
        elif attention_backend == "cuda":
            from operators.kv.cuda import (
                store_fp8,
                store_int8,
            )
            from operators.kv_scoring.cuda import (
                store_fp8_with_score,
                store_int8_with_score,
            )

            is_int8 = mode is KVQuantMode.INT8_PER_TOKEN_HEAD
            scored_impl = store_int8_with_score if is_int8 else store_fp8_with_score
            plan = (
                store_int8 if is_int8 else store_fp8,
                varlen_prefill_cuda,
                paged_prefill_quantized_cuda,
                (paged_decode_quantized_cuda if is_int8 else paged_decode_quantized_fp8_cuda),
            )
        else:
            raise ValueError(f"量化 KV 消费端只支持 triton 或 cuda，收到 {attention_backend!r}")

        if prefill_backend == "flash_attn":
            if attention_backend != "cuda":
                raise ValueError("quantized_prefill_backend='flash_attn' 只支持 attention_backend='cuda'")
            # 只替换两条 prefill 消费端；KV 写入与 decode 仍是上面的 CUDA 实现。
            plan = (plan[0], varlen_prefill_flash, paged_prefill_quantized_flash, plan[3])
        elif prefill_backend != "native":
            raise ValueError(f"quantized_prefill_backend 只支持 native 或 flash_attn，收到 {prefill_backend!r}")

        (
            self._store_impl,
            self._fresh_prefill_impl,
            self._paged_prefill_impl,
            self._decode_impl,
        ) = plan
        self._scored_store_impl = scored_impl
        self.mode = mode
        self.attention_backend = attention_backend
        self.prefill_backend = prefill_backend
        self.payload_dtype = self._PAYLOAD_DTYPE[mode]

    def preprocess_and_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        _require_int8_storage(storage, self.payload_dtype)

        if storage.score_sum is None:
            from operators.attention.cuda import (
                fused_qk_norm_rope_quant_store,
            )

            return fused_qk_norm_rope_quant_store(
                qkv,
                positions,
                q_norm_weight,
                k_norm_weight,
                eps,
                cos_sin_cache,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
            )

        from operators.kv_scoring.cuda import (
            fused_qk_norm_rope_quant_store_with_score,
        )

        return fused_qk_norm_rope_quant_store_with_score(
            qkv,
            positions,
            q_norm_weight,
            k_norm_weight,
            eps,
            cos_sin_cache,
            metadata.slot_mapping,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            storage.score_sum,
            layer_id=storage.layer_id,
        )

    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage, self.payload_dtype)
        if not _has_storage(storage):
            return

        if storage.score_sum is None:
            self._store_impl(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
            )
        else:
            self._scored_store_impl(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                storage.score_sum,
                layer_id=storage.layer_id,
            )

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        # Fresh prefill 读取本轮原精度 K/V。
        if metadata.block_tables is None:
            return self._fresh_prefill_impl(q, k, v, metadata, softmax_scale)

        # 单 token/sequence 的 mixed group 直接走 decode kernel。
        decode_context_lens = getattr(metadata, "context_lens", None)
        if decode_context_lens is not None:
            if q.size(0) != decode_context_lens.numel():
                raise ValueError(
                    "带 context_lens 的 prefill 组必须每条序列恰好一行 query："
                    f"{q.size(0)} 行 vs "
                    f"{decode_context_lens.numel()} 条序列"
                )
            return self.decode_cached(q, storage, metadata, softmax_scale)

        # Prefix/chunked prefill 从量化 paged cache 读取。
        return self._paged_prefill_impl(q, storage, metadata, softmax_scale)

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        _require_int8_storage(storage, self.payload_dtype)
        return self._decode_impl(q, storage, metadata, softmax_scale)


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "triton",
    quantized_prefill_backend: str = "native",
) -> KVCacheBackend:
    """按 KV dtype、attention backend 与量化 KV 的 prefill 消费端构造执行方案。"""
    return _build_kv_backend(
        get_kv_quant_mode(kvcache_dtype),
        attention_backend,
        quantized_prefill_backend,
    )


@lru_cache
def _build_kv_backend(
    mode: KVQuantMode,
    attention_backend: str,
    quantized_prefill_backend: str,
) -> KVCacheBackend:
    # 实例缓存会固定构造期绑定的 backend callable。
    if mode is KVQuantMode.NONE:
        if quantized_prefill_backend != "native":
            raise ValueError("quantized_prefill_backend 只对量化 KV 生效，原精度 KV 必须保持 'native'")
        return Fp16KVBackend(attention_backend)
    if mode not in QuantizedKVBackend._PAYLOAD_DTYPE:
        raise AssertionError(f"未处理的 KV 量化模式: {mode}")
    if attention_backend == "flash_attn":
        raise ValueError("8-bit KV Cache 不支持 flash_attn attention backend")
    return QuantizedKVBackend(mode, attention_backend, quantized_prefill_backend)


_KV_BACKEND: KVCacheBackend | None = None


def set_kv_backend(backend: KVCacheBackend) -> None:
    """设置当前进程共享的 KV backend。"""
    global _KV_BACKEND
    _KV_BACKEND = backend


def get_kv_backend() -> KVCacheBackend:
    """返回当前进程共享的 KV backend。

    Raises:
        RuntimeError: 尚未由 ``install_process_backends`` 设置。
    """
    if _KV_BACKEND is None:
        raise RuntimeError("KV backend 未初始化，需先由 install_process_backends 调用 set_kv_backend")
    return _KV_BACKEND
