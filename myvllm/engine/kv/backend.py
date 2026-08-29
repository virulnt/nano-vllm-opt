"""一次 Attention 调用内的 KV 写入与 attention 计算后端。"""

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


# Backend callable 在 backend 构造时绑定；wrapper 保留 lazy import，避免导入 CUDA 主线时
# 顺带加载 Triton 实现。所有 consumer wrapper 使用同一份 engine-side 调用契约。
def store_kvcache(k, v, slot_mapping, k_cache, v_cache):
    # engine 契约是 (k, v, slot_mapping, k_cache, v_cache)，triton 实现的位置参数顺序是
    # (k, v, k_cache, v_cache, slot_mapping)——这里做换位转发，位置参数顺序写错会把
    # slot_mapping 当 k_cache 传进 kernel，静默写坏 KV。
    from operators.kv.triton import store_kvcache as impl

    return impl(k, v, k_cache, v_cache, slot_mapping)


# 驱逐分数页是 operators.kv_scoring 的可选能力：分数页存在时才 import 并调用带分数的入口，
# 主线 store 入口不接受 score_sum。原精度 K/V 的分数由独立 kernel 归约，与 payload scatter 顺序无关。
def store_kvcache_score_triton(k, v, slot_mapping, k_cache, score_sum, *, layer_id):
    from operators.kv_scoring.triton import store_fp16_score as impl

    return impl(k, v, slot_mapping, k_cache, score_sum, layer_id=layer_id)


def store_kvcache_score_cuda(k, v, slot_mapping, k_cache, score_sum, *, layer_id):
    from operators.kv_scoring.cuda import store_fp16_score as impl

    return impl(k, v, slot_mapping, k_cache, score_sum, layer_id=layer_id)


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


def _varlen_prefill_cuda(q, k, v, metadata, softmax_scale, block_table=None):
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


def varlen_prefill_cuda(q, k, v, metadata, softmax_scale):
    return _varlen_prefill_cuda(q, k, v, metadata, softmax_scale)


def _varlen_prefill_flash(q, k, v, metadata, softmax_scale, block_table=None):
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


def varlen_prefill_flash(q, k, v, metadata, softmax_scale):
    return _varlen_prefill_flash(q, k, v, metadata, softmax_scale)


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
    return _varlen_prefill_cuda(q, storage.k_cache, storage.v_cache, metadata, softmax_scale, metadata.block_tables)


def paged_prefill_flash(q, storage, metadata, softmax_scale):
    return _varlen_prefill_flash(q, storage.k_cache, storage.v_cache, metadata, softmax_scale, metadata.block_tables)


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
    from operators.attention.triton.prefill import paged_prefill_quantized_triton as impl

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


def paged_decode_quantized(q, storage, metadata, softmax_scale):
    from operators.attention.triton.paged_decode_quantized import paged_decode_quantized as impl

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
    from operators.attention.cuda.kernel import paged_decode_quantized_cuda_auto

    return _paged_decode_quantized_cuda(paged_decode_quantized_cuda_auto, q, storage, metadata, softmax_scale)


def paged_decode_quantized_fp8_cuda(q, storage, metadata, softmax_scale):
    from operators.attention.cuda.kernel import paged_decode_quantized_fp8_cuda_auto

    return _paged_decode_quantized_cuda(paged_decode_quantized_fp8_cuda_auto, q, storage, metadata, softmax_scale)


@dataclass(slots=True)
class KVCacheStorage:
    """单层 K/V、可选缩放页和共享 token-head 驱逐分数的轻量视图。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None
    score_sum: torch.Tensor | None = None
    layer_id: int = -1


class KVCacheBackend(Protocol):
    """Attention 的 KV 写入与读取策略接口。

    ``prefill`` 和 ``decode`` 必须先把本轮 K/V 写入 ``storage``，再按
    ``metadata`` 选择 dense 或 paged 读取；返回张量保持 query 的逻辑 shape。
    """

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
        """只消费已经写入的 paged cache，不触发 K/V store。"""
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
        """执行 Qwen3 decode 的融合 Q/K 前处理并写入 KV。"""
        ...


def _import_flash_attn():
    """延迟导入可选的 flash-attn 对照后端。"""
    try:
        import flash_attn
    except ImportError as error:
        raise ImportError(
            "attention_backend='flash_attn' 需要 flash-attn 库（仅用于对比基线），默认 triton 后端无需安装"
        ) from error
    return flash_attn


class Fp16KVBackend:
    """保持模型 dtype KV Cache 的无状态 backend。

    开启 score 驱逐时，FP16/BF16 scatter 之后再由 ``operators.kv_scoring`` 的独立归约核在
    写入前的 K/V 上更新 FP32 分数页；payload 不量化不等于省略驱逐元数据。
    ``attention_backend="cuda"`` 走原生 CUDA FP16/BF16 scatter、score、varlen/paged prefill 与
    paged decode，不会回落 Triton。
    """

    def __init__(self, attention_backend: str = "triton"):
        if attention_backend == "cuda":
            from operators.kv.cuda import store_fp16 as store_impl

            score_impl = store_kvcache_score_cuda
        else:
            store_impl = store_kvcache
            score_impl = store_kvcache_score_triton
        try:
            self._fresh_prefill_impl, self._paged_prefill_impl, self._decode_impl = {
                "triton": (varlen_prefill_triton, paged_prefill_triton, paged_decode_triton),
                "cuda": (varlen_prefill_cuda, paged_prefill_cuda, paged_decode_cuda),
                "flash_attn": (varlen_prefill_flash, paged_prefill_flash, paged_decode_flash),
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
        if _has_storage(storage):
            self._store_impl(k, v, metadata.slot_mapping, storage.k_cache, storage.v_cache)
            if storage.score_sum is not None:
                self._score_impl(
                    k, v, metadata.slot_mapping, storage.k_cache, storage.score_sum, layer_id=storage.layer_id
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


def _validated_prefill_groups(metadata: Context, num_query_rows: int) -> tuple[PrefillGroup, ...] | None:
    """校验 mixed-prefill 分段完整覆盖 query，避免部分行静默漏算。"""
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


def _require_int8_storage(storage: KVCacheStorage, payload_dtype: torch.dtype = torch.int8) -> None:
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


class TorchReferenceKVBackend:
    """纯 PyTorch INT8 路径，作为融合 kernel 的长期 correctness oracle。"""

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage)
        if _has_storage(storage):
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
                    k, v, metadata.slot_mapping, storage.k_cache, storage.score_sum, layer_id=storage.layer_id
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
            return self._prefill_attention(q, k, v, storage, metadata, softmax_scale)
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


class QuantizedKVBackend:
    """融合写入、普通高精度 prefill 与融合 8-bit decode 的真实路径。

    格式（``mode``）与消费端实现（``attention_backend``）是两个正交字段：本类是
    两者的唯一调度骨架，`build_kv_backend` 按 `(mode, attention_backend)` 组合
    实例化，不可实现的组合在那里显式报错。``attention_backend`` 接受
    ``"triton"`` 或 ``"cuda"``。CUDA 的 INT8 写入与单核/split-K decode 已接线；
    FP8 写入与单核/split-K decode 也已接入；FP8 与 INT8 decode 共享原生 CUDA warp
    协作映射，只在 payload widening 阶段分化。新鲜 prefill 有意读本轮**原精度** K/V——该不变式约束的是数值
    精度而非执行后端，因此与分页分支一样按 attention_backend 派发到 varlen
    CUDA/Triton kernel；分页（decode、prefix/chunked 命中）prefill 走 consumer-fused
    CUDA/Triton kernel。mixed batch 由 ``Context.prefill_groups`` 在同一次 model forward
    内切成连续 run：全批只写一次 cache，fresh run 仍读取原精度 K/V，避免被批内 decode
    的 block table 粗粒度升级为量化分页回读。两处都不静默切换。跨 backend 的等价性
    判据是数值容差与端到端 token 一致，不是逐位相同（见 prefill 内注释）。
    """

    _PAYLOAD_DTYPE = {
        KVQuantMode.INT8_PER_TOKEN_HEAD: torch.int8,
        KVQuantMode.FP8_PER_TOKEN_HEAD: torch.float8_e4m3fn,
    }

    def __init__(self, mode: KVQuantMode, attention_backend: str = "triton"):
        if mode not in self._PAYLOAD_DTYPE:
            raise ValueError(f"QuantizedKVBackend 不支持的 KV 量化模式: {mode}")
        if attention_backend == "triton":
            from operators.kv.triton import quantize_and_scatter_per_token_head as store_impl
            from operators.kv_scoring.triton import quantize_and_scatter_per_token_head_with_score as scored_impl

            plan = (store_impl, varlen_prefill_triton, paged_prefill_quantized_triton, paged_decode_quantized)
        elif attention_backend == "cuda":
            from operators.kv.cuda import store_fp8, store_int8
            from operators.kv_scoring.cuda import store_fp8_with_score, store_int8_with_score

            is_int8 = mode is KVQuantMode.INT8_PER_TOKEN_HEAD
            scored_impl = store_int8_with_score if is_int8 else store_fp8_with_score
            plan = (
                store_int8 if is_int8 else store_fp8,
                varlen_prefill_cuda,
                paged_prefill_quantized_cuda,
                paged_decode_quantized_cuda if is_int8 else paged_decode_quantized_fp8_cuda,
            )
        else:
            raise ValueError(f"量化 KV 消费端只支持 triton 或 cuda，收到 {attention_backend!r}")
        self._store_impl, self._fresh_prefill_impl, self._paged_prefill_impl, self._decode_impl = plan
        # 量化路径的分数在同一个融合写核内归约；分数页存在时整次写入改走 kv_scoring 的带分数入口。
        self._scored_store_impl = scored_impl
        self.mode = mode
        self.attention_backend = attention_backend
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
            from operators.attention.cuda import fused_qk_norm_rope_quant_store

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

        from operators.kv_scoring.cuda import fused_qk_norm_rope_quant_store_with_score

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
                k, v, metadata.slot_mapping, storage.k_cache, storage.v_cache, storage.k_scale_cache, storage.v_scale_cache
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
            return self._prefill_attention(q, k, v, storage, metadata, softmax_scale)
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

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        if metadata.block_tables is None:
            # Fresh prefill 始终消费本轮原精度 K/V；构造期绑定的 callable 只决定实现。
            return self._fresh_prefill_impl(q, k, v, metadata, softmax_scale)
        # 组内每条序列只有 1 个 query token（混批里的 decode 行）时改走 decode kernel。
        # tiled paged prefill 的 CTA 无论 q_len 都要扫描完整可见 KV；分组由 ModelRunner
        # 在 host 侧切好，这里只读元数据，不引入设备同步。
        decode_context_lens = getattr(metadata, "context_lens", None)
        if decode_context_lens is not None:
            # 该分支的前提是「每条序列恰好一行 query」——decode kernel 按这个形状寻址。
            # 形状对不上时显式报错，不退回 prefill kernel：静默换路径会让这条优化在别的
            # 调用方手里变成难以察觉的性能悬崖或错误结果。
            if q.size(0) != decode_context_lens.numel():
                raise ValueError(
                    "带 context_lens 的 prefill 组必须每条序列恰好一行 query："
                    f"{q.size(0)} 行 vs {decode_context_lens.numel()} 条序列"
                )
            return self.decode_cached(q, storage, metadata, softmax_scale)

        # decode/prefix/chunked：可见 KV 位于分页量化 cache，走 consumer-fused read。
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
        _require_int8_storage(storage, self.payload_dtype)
        return self._decode_impl(q, storage, metadata, softmax_scale)


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "triton",
) -> KVCacheBackend:
    """按规范化 KV dtype 与 attention backend 构造并缓存执行方案。"""
    return _build_kv_backend(get_kv_quant_mode(kvcache_dtype), attention_backend)


@lru_cache
def _build_kv_backend(mode: KVQuantMode, attention_backend: str) -> KVCacheBackend:
    # 缓存的实例把构造期 callable 冻结成实例属性；测试要替换 wrapper 实现必须直接构造
    # `Fp16KVBackend`/`QuantizedKVBackend`，不能先 monkeypatch 模块级函数再经这里构造——
    # 缓存命中会把 patch 前绑定的 callable 继续用给同进程后续所有同 (mode, backend) 请求，
    # `monkeypatch.undo()` 也无法逆转已经烤进缓存实例的绑定。
    if mode is KVQuantMode.NONE:
        return Fp16KVBackend(attention_backend)
    if mode not in QuantizedKVBackend._PAYLOAD_DTYPE:
        raise AssertionError(f"未处理的 KV 量化模式: {mode}")
    if attention_backend == "flash_attn":
        raise ValueError("8-bit KV Cache 不支持 flash_attn attention backend")
    return QuantizedKVBackend(mode, attention_backend)


_KV_BACKEND: KVCacheBackend | None = None


def set_kv_backend(backend: KVCacheBackend) -> None:
    """设置当前进程所有 Attention 模块共享的 KV backend。"""
    global _KV_BACKEND
    _KV_BACKEND = backend


def get_kv_backend() -> KVCacheBackend:
    """返回当前进程所有 Attention 层共享的 KV backend。"""
    global _KV_BACKEND
    if _KV_BACKEND is None:
        _KV_BACKEND = build_kv_backend("fp16", "triton")
    return _KV_BACKEND
