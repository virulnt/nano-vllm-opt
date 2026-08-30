"""KV Cache dtype 名称与量化模式映射。"""

from operators.kv.contracts import (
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
    "fp16": KVQuantMode.NONE,
    "int8_per_token_head": KVQuantMode.INT8_PER_TOKEN_HEAD,
    "fp8_per_token_head": KVQuantMode.FP8_PER_TOKEN_HEAD,
}

_ALIASES: dict[str, str] = {
    "int8": "int8_per_token_head",
}

CANONICAL_KVCACHE_DTYPES: tuple[str, ...] = tuple(_MODE_BY_NAME)


def normalize_kvcache_dtype(kvcache_dtype: str) -> str:
    """返回规范化的 KV Cache dtype 名称。"""
    name = _ALIASES.get(kvcache_dtype, kvcache_dtype)
    if name not in _MODE_BY_NAME:
        raise ValueError(
            f"未知 kvcache_dtype: {kvcache_dtype!r} （应为 {sorted(_MODE_BY_NAME)} 之一，或别名 {sorted(_ALIASES)}）"
        )
    return name


def get_kv_quant_mode(kvcache_dtype: str) -> KVQuantMode:
    """返回对应的 KV 量化模式。"""
    return _MODE_BY_NAME[normalize_kvcache_dtype(kvcache_dtype)]
