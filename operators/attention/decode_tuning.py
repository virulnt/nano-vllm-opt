"""量化 paged decode 的 backend-neutral host split 路由契约。
CUDA 与 Triton 各自负责 launch/workspace，不能反向导入对方的 kernel helper。"""

from __future__ import annotations

import functools
import math

import torch

# Triton 单核与 split-K 第一阶段必须用同一 launch 配置；放在此无 backend import 的
# 模块中，避免 split 实现反向依赖单核 wrapper。
DECODE_NUM_WARPS = 4
MAX_QUANTIZED_DECODE_SPLITS = 16

# 目标驻留 CTA 数 = SM 数 × 本常量。decode CTA 只有 128 线程且 shared memory 很小，
# 一个 SM 能同时驻留多个；按 SM 数本身估并行度会在低并发下严重低估所需 split 数
# （batch=1 时不切分只有 batch*num_q_heads = 32 个 CTA）。
TARGET_RESIDENT_CTAS_PER_SM = 16

# 单个 split-K CTA 串行扫描的目标 token 数。decode 的 online softmax 是一条长依赖链，
# 单 CTA 的 token 数决定延迟；这是延迟隐藏意义上的阈值，不是占用率意义上的。
TOKENS_PER_SPLIT = 128

# 串行下界单独设上限：机器填满后继续切分只会增加 merge 与 partial 写回开销；
# 它不能与补足 CTA 并行度的占用率下界共用上限。
MAX_SERIAL_SPLITS = 4


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def auto_quantized_decode_num_splits(
    max_context_len: int,
    num_q_heads: int,
    batch: int,
    *,
    sm_count: int | None = None,
) -> int:
    """按 host-side shape 返回有界 split 数，不读取 device tensor。

        batch * q_heads -> 补足并行 CTA 数 --+
                                           +-> max -> split 数
        context 长度 -> 限制每 CTA 扫描量 --+

    两项分别受 MAX_QUANTIZED_DECODE_SPLITS 和 MAX_SERIAL_SPLITS 限制。
    CUDA / Triton 共用此规则，CUDA 另按驻留 CTA 数调整。
    CUDA graph 使用显式 split 数或捕获时的结果，不从设备读取 context_lens。
    """
    if max_context_len <= 0 or batch <= 0 or num_q_heads <= 0:
        return 1
    if sm_count is None:
        sm_count = _sm_count(torch.cuda.current_device())
    # 不切分时的 CTA 数就是 batch * num_q_heads（grid=(batch, q_head)）。
    by_occupancy = min(
        math.ceil(sm_count * TARGET_RESIDENT_CTAS_PER_SM / (batch * num_q_heads)),
        MAX_QUANTIZED_DECODE_SPLITS,
    )
    by_serial = min(math.ceil(max_context_len / TOKENS_PER_SPLIT), MAX_SERIAL_SPLITS)
    return max(1, by_occupancy, by_serial)
