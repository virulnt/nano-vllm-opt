"""KV Cache dtype 名称与量化模式映射。"""

from operators.kv.quant import (
    KVQuantMode,
    has_scale_cache,
    payload_dtype,
    quant_bounds,
)

__all__ = [
    "CANONICAL_KVCACHE_DTYPES",
    "KVQuantMode",
    "get_kv_quant_mode",
    "has_scale_cache",
    "normalize_kvcache_dtype",
    "payload_dtype",
    "quant_bounds",
]


_MODE_BY_NAME: dict[str, KVQuantMode] = {
    "bf16": KVQuantMode.NONE,
    "fp8": KVQuantMode.FP8_PER_TOKEN_HEAD,
}

CANONICAL_KVCACHE_DTYPES: tuple[str, ...] = tuple(_MODE_BY_NAME)
_ALIASES = {"fp16": "bf16", "fp8_per_token_head": "fp8"}


def normalize_kvcache_dtype(kvcache_dtype: str) -> str:
    """返回规范化的 KV Cache dtype 名称。"""
    name = _ALIASES.get(kvcache_dtype, kvcache_dtype)
    if name not in _MODE_BY_NAME:
        raise ValueError(
            f"未知 kvcache_dtype: {kvcache_dtype!r} （应为 {sorted(_MODE_BY_NAME)} 之一）"
        )
    return name


def get_kv_quant_mode(kvcache_dtype: str) -> KVQuantMode:
    """返回对应的 KV 量化模式。"""
    return _MODE_BY_NAME[normalize_kvcache_dtype(kvcache_dtype)]
