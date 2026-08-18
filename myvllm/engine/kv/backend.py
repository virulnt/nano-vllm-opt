"""单次 Attention 调用的 KV 写入与 attention backend。"""

from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar, Protocol

import torch

from myvllm.engine.kv.flashinfer import run_fresh as varlen_prefill_flashinfer
from myvllm.engine.kv.flashinfer import run_paged as paged_prefill_flashinfer
from myvllm.engine.kv.quant import KVQuantMode, get_kv_quant_mode
from myvllm.utils.context import Context, PrefillGroup


def store_kvcache(k, v, slot_mapping, k_cache, v_cache):
    """延迟导入 CUDA KV store，供未绑定 backend 的调用方使用。"""
    from operators.kv.cuda import store_fp16 as impl

    return impl(k, v, slot_mapping, k_cache, v_cache)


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



class Fp16KVBackend:
    """FP16/BF16 KV backend：写入走自研 CUDA store，prefill / decode 全部走 FlashInfer。"""

    def __init__(self, attention_backend: str = "flashinfer"):
        from operators.kv.cuda import store_fp16 as store_impl

        if attention_backend != "flashinfer":
            raise ValueError(f"原精度 KV 的 attention_backend 只支持 'flashinfer'，实际 {attention_backend!r}")
        self._fresh_prefill_impl = varlen_prefill_flashinfer
        self._paged_prefill_impl = paged_prefill_flashinfer
        self._decode_impl = paged_prefill_flashinfer
        self._store_impl = store_impl
        self._score_impl = store_kvcache_score_cuda
        self.attention_backend = attention_backend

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
        groups = _validated_prefill_groups(metadata, q.size(0))
        self._store(k, v, storage, metadata)
        if groups:
            return torch.cat([
                self._prefill_attention(q[g.query_start:g.query_end], k[g.query_start:g.query_end],
                                        v[g.query_start:g.query_end], storage, g, softmax_scale)
                for g in groups
            ], dim=0)
        return self._prefill_attention(q, k, v, storage, metadata, softmax_scale)

    def _prefill_attention(self, q, k, v, storage, metadata, softmax_scale):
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


def _require_fp8_storage(
    storage: KVCacheStorage,
    payload_dtype: torch.dtype = torch.float8_e4m3fn,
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


class QuantizedKVBackend(_GroupedPrefillBackend):
    """FP8 KV 写入与 attention backend 调度。"""

    _PAYLOAD_DTYPE: ClassVar[dict[KVQuantMode, torch.dtype]] = {
        KVQuantMode.FP8_PER_TOKEN_HEAD: torch.float8_e4m3fn,
    }

    def __init__(
        self,
        mode: KVQuantMode,
        attention_backend: str = "flashinfer",
        prefill_backend: str = "flashinfer",
    ):
        if mode not in self._PAYLOAD_DTYPE:
            raise ValueError(f"QuantizedKVBackend 不支持的 KV 量化模式: {mode}")

        from operators.kv.cuda import store_fp8
        from operators.kv_scoring.cuda import store_fp8_with_score

        scored_impl = store_fp8_with_score
        if attention_backend != "flashinfer":
            raise ValueError(f"量化 KV 的 attention_backend 只支持 'flashinfer'，实际 {attention_backend!r}")
        if prefill_backend not in ("auto", "flashinfer"):
            raise ValueError(f"quantized_prefill_backend 只支持 'auto' / 'flashinfer'，实际 {prefill_backend!r}")
        # 新鲜 prefill 读本步原精度 K/V；分页 prefill 直读 FP8 payload 与 per-(token, head) scale。
        # decode 与分页 prefill 同为 FlashInfer 分页调用（decode 用 decode wrapper 的规划）。
        plan = (store_fp8, varlen_prefill_flashinfer, paged_prefill_flashinfer, paged_prefill_flashinfer)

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


    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_fp8_storage(storage, self.payload_dtype)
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
        _require_fp8_storage(storage, self.payload_dtype)
        return self._decode_impl(q, storage, metadata, softmax_scale)


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "flashinfer",
    quantized_prefill_backend: str = "flashinfer",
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
        return Fp16KVBackend(attention_backend)
    if mode not in QuantizedKVBackend._PAYLOAD_DTYPE:
        raise AssertionError(f"未处理的 KV 量化模式: {mode}")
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
