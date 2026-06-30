"""KV Cache 量化模式的唯一事实源。

`kvcache_dtype` 是引擎的输入字符串，`KVQuantMode` 是执行路径的枚举。全仓的量化路径
分派一律经这里的枚举，**不得**在别处写 `kvcache_dtype == "int8"` 或
`kvcache_dtype.startswith("fp8")` 这类字符串判断——多处字符串比较是"新增一档量化就
漏改一处"的经典来源，而漏改的表现是静默走错路径，不是报错。

命名与兼容：正式名是 `fp16` / `int8_per_token_head` / `fp8_per_token_head`；
`int8` 保留为 `int8_per_token_head` 的**输入别名**，由 `normalize_kvcache_dtype`
在 `Config.__post_init__` 里就地规范化。保留别名的原因是 `results/` 里全部已发布报告
的复现命令都带着 `kvcache_dtype="int8"`，而那些结果是本项目的裁决依据之一；别名只做
名字规范化，不改变任何执行路径，因此不属于禁止的静默 fallback。

枚举取整数值而非字符串值：写侧 kernel 以整数 constexpr 做编译期特化，constexpr 需要整数。

8-bit 两档共用 **scale-only 对称**契约：payload 是有符号 8 位（INT8 或 FP8 E4M3），
缩放页是 per-token-per-KV-head 的单个 FP32，没有零点。契约本身的数学在
`operators/kv_cache/`，本模块只负责"哪个模式对应哪种 payload dtype 与量化边界"。
"""

from enum import Enum

import torch


class KVQuantMode(Enum):
    """KV payload 的量化契约。

    Attributes:
        NONE: 原精度 KV，payload 即模型 dtype，无缩放页。
        INT8_PER_TOKEN_HEAD: 8-bit 整数 payload，per-token-per-KV-head 缩放。
        FP8_PER_TOKEN_HEAD: FP8 E4M3 payload，per-token-per-KV-head 缩放。
    """

    NONE = 0
    INT8_PER_TOKEN_HEAD = 1
    FP8_PER_TOKEN_HEAD = 2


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
            f"未知 kvcache_dtype: {kvcache_dtype!r}（应为 "
            f"{sorted(_MODE_BY_NAME)} 之一，或别名 {sorted(_ALIASES)}）"
        )
    return name


def get_kv_quant_mode(kvcache_dtype: str) -> KVQuantMode:
    """按输入名（含别名）取量化模式。

    Raises:
        ValueError: 名字既不是规范名也不是已知别名。
    """
    return _MODE_BY_NAME[normalize_kvcache_dtype(kvcache_dtype)]


def payload_dtype(mode: KVQuantMode, model_dtype: torch.dtype) -> torch.dtype:
    """返回该模式下 KV payload 的存储 dtype。

    Args:
        mode: 量化模式。
        model_dtype: 模型权重/激活 dtype，只有 `NONE` 用得上。

    Returns:
        `NONE` 为 `model_dtype`；INT8 档为 `torch.int8`（signed，非旧契约的 uint8）；
        FP8 档为 `torch.float8_e4m3fn`。
    """
    if mode is KVQuantMode.NONE:
        return model_dtype
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        return torch.int8
    return torch.float8_e4m3fn


def quant_bounds(mode: KVQuantMode) -> tuple[float, float]:
    """返回 payload 的可表示区间 `(qmin, qmax)`。

    FP8 的边界取自 `torch.finfo`，不硬编码 448：E4M3 的 `fn` 变体没有 Inf 编码，
    超界输入在 torch 侧转换成 NaN 而不是饱和，写侧必须按这个上界钳位。

    Raises:
        ValueError: `NONE` 没有量化边界。
    """
    if mode is KVQuantMode.NONE:
        raise ValueError("原精度 KV 没有量化边界")
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        info = torch.iinfo(torch.int8)
        return float(info.min), float(info.max)
    info = torch.finfo(torch.float8_e4m3fn)
    return -float(info.max), float(info.max)


def has_scale_cache(mode: KVQuantMode) -> bool:
    """该模式是否需要与 payload 同生命周期的缩放页。"""
    return mode is not KVQuantMode.NONE
