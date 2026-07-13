"""定义 KV Cache dtype 的规范名、执行枚举与 payload 契约。

INT8/FP8 都是每 token、每 KV head 一个 FP32 scale 且无零点，scale 页必须与 payload 同生命周期；未知名称显式报错，``int8`` 仅规范化为兼容别名。
"""

from operators.kv_cache.contracts import KVQuantMode, has_scale_cache, payload_dtype, quant_bounds

# 保留引擎侧导入路径：配置名/别名属于 myvllm，存储枚举与数值边界属于 operators。
__all__ = [
    "CANONICAL_KVCACHE_DTYPES",
    "KVQuantMode",
    "get_kv_quant_mode",
    "has_scale_cache",
    "normalize_kvcache_dtype",
    "payload_dtype",
    "quant_bounds",
]


# 规范名 → 模式。键就是 `Config.kvcache_dtype` 断言认可的全部取值。
_MODE_BY_NAME: dict[str, KVQuantMode] = {
    "fp16": KVQuantMode.NONE,
    "int8_per_token_head": KVQuantMode.INT8_PER_TOKEN_HEAD,
    "fp8_per_token_head": KVQuantMode.FP8_PER_TOKEN_HEAD,
}

# 输入别名 → 规范名。只增不改：删掉某个别名会让引用它的历史复现命令失效。
_ALIASES: dict[str, str] = {
    "int8": "int8_per_token_head",
}

CANONICAL_KVCACHE_DTYPES: tuple[str, ...] = tuple(_MODE_BY_NAME)


def normalize_kvcache_dtype(kvcache_dtype: str) -> str:
    """把输入名（含别名）规范化成 `CANONICAL_KVCACHE_DTYPES` 里的名字。

    Args:
        kvcache_dtype: 引擎输入的 KV payload 精度名。

    Returns:
        规范名。

    Raises:
        ValueError: 名字既不是规范名也不是已知别名。
    """
    name = _ALIASES.get(kvcache_dtype, kvcache_dtype)
    if name not in _MODE_BY_NAME:
        raise ValueError(
            f"未知 kvcache_dtype: {kvcache_dtype!r}（应为 {sorted(_MODE_BY_NAME)} 之一，或别名 {sorted(_ALIASES)}）"
        )
    return name


def get_kv_quant_mode(kvcache_dtype: str) -> KVQuantMode:
    """按输入名（含别名）取量化模式。

    Raises:
        ValueError: 名字既不是规范名也不是已知别名。
    """
    return _MODE_BY_NAME[normalize_kvcache_dtype(kvcache_dtype)]

