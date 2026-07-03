"""定义 KV Cache dtype 的规范名、执行枚举与 payload 契约。

INT8/FP8 都是每 token、每 KV head 一个 FP32 scale 且无零点，scale 页必须与 payload 同生命周期；未知名称显式报错，``int8`` 仅规范化为兼容别名。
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
            f"未知 kvcache_dtype: {kvcache_dtype!r}（应为 {sorted(_MODE_BY_NAME)} 之一，或别名 {sorted(_ALIASES)}）"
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
    """返回写核钳位用的逻辑量化区间 `(qmin, qmax)`。

    INT8 为 `(-127, 127)`：分母是 `iinfo(int8).max == 127`，不是 128，
    `-128` 因此是逻辑区间之外、物理存储里不使用的编码（见 `payload_storage_bounds`）。
    FP8 的边界取自 `torch.finfo`，不硬编码 448：E4M3 的 `fn` 变体没有 Inf 编码，
    超界输入在 torch 侧转换成 NaN 而不是饱和，写侧必须按这个上界钳位；FP8 的逻辑
    区间与物理存储区间重合，不存在 INT8 那种两个概念混淆。

    Raises:
        ValueError: `NONE` 没有量化边界。
    """
    if mode is KVQuantMode.NONE:
        raise ValueError("原精度 KV 没有量化边界")
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        qmax = float(torch.iinfo(torch.int8).max)
        return -qmax, qmax
    info = torch.finfo(torch.float8_e4m3fn)
    return -float(info.max), float(info.max)


def payload_storage_bounds(mode: KVQuantMode) -> tuple[float, float]:
    """返回 payload 的物理存储可表示区间 `(min, max)`，仅供诊断与断言。

    INT8 为 `(-128, 127)`：signed `torch.int8` 的全表示范围；`-128` 对任何有限输入
    都不可达（写核钳位到 `quant_bounds` 的 `-127`），只在非有限输入的 NaN 分支
    历史上出现过，现按契约收敛到 `scale=1, payload=0`，因此这条边界不再被写入。
    FP8 与 `quant_bounds` 重合，理由同上。

    Raises:
        ValueError: `NONE` 没有存储区间。
    """
    if mode is KVQuantMode.NONE:
        raise ValueError("原精度 KV 没有存储区间")
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        info = torch.iinfo(torch.int8)
        return float(info.min), float(info.max)
    info = torch.finfo(torch.float8_e4m3fn)
    return -float(info.max), float(info.max)


def has_scale_cache(mode: KVQuantMode) -> bool:
    """该模式是否需要与 payload 同生命周期的缩放页。"""
    return mode is not KVQuantMode.NONE
