"""量化 paged decode 的 backend-neutral host split 路由契约。
CUDA 与 Triton 各自负责 launch/workspace，不能反向导入对方的 kernel helper。"""

from __future__ import annotations

import functools
import math

import torch

MAX_QUANTIZED_DECODE_SPLITS = 16

# 目标驻留 CTA 数 = SM 数 × 本常量。decode CTA 只有 128 线程且 shared memory 很小，
# 一个 SM 能同时驻留多个；按 SM 数本身估并行度会在低并发下严重低估所需 split 数
# （batch=1 时不切分只有 batch*num_q_heads = 32 个 CTA）。
TARGET_RESIDENT_CTAS_PER_SM = 16

# 单个 split-K CTA 串行扫描的目标 token 数。decode 的 online softmax 是一条长依赖链，
# 单 CTA 的 token 数决定延迟；这是延迟隐藏意义上的阈值，不是占用率意义上的。
TOKENS_PER_SPLIT = 128

# 串行下界单独设上限：机器一旦被填满，再切只剩 merge 与 partial 写回的开销。
# 实测（RTX 4070 SUPER，Qwen3-4B GQA 32:8）batch=32/context=512 与 batch=64/context=768
# 从 4 切到 8 会各退 5%，而低并发格从 8 切到 16 仍有 14%–35% 收益——所以两个下界
# 不能共用同一个上限：占用率下界是在补并行度，串行下界只是在断依赖链。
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

    取两个下界的较大者：填满机器所需的切分数，和把单 CTA 串行 token 数压到
    ``TOKENS_PER_SPLIT`` 所需的切分数。两者刻画的是不同瓶颈——前者管低并发下 CTA 太少，
    后者管高并发下单条 online softmax 依赖链太长——只看其中一个都会漏掉另一半，
    且两者的上限不同（见 ``MAX_SERIAL_SPLITS``）。

    这是 INT8 与 FP8 两条 CUDA 路径以及 Triton 路径共用的唯一路由：三者共用同一套
    kernel 与线程映射，没有理由用不同目标。CUDA graph 调用方传显式 split 数，或保留
    capture 时的路由；这里绝不对 ``context_lens`` 做 ``.item()`` 等 device-to-host 同步。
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
