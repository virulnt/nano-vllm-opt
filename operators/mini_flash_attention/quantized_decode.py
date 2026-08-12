"""量化 paged decode 的 backend-neutral host 路由契约。

这里只保存不依赖 Triton/CUDA kernel 实现的 split 上限与 occupancy 启发式。CUDA 与
Triton backend 分别负责 launch 和 workspace，不能反向 import 对方来获取 host helper。
"""

from __future__ import annotations

import functools
import math

import torch

MAX_QUANTIZED_DECODE_SPLITS = 8
SPLIT_K_MIN_CONTEXT = 2048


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

    目标是在长上下文、低并发 decode 下提供约一 CTA/SM 的并行度。CUDA graph 调用方
    传显式 split 数，或保留 capture 时的单核路由；这里绝不对 ``context_lens`` 做
    ``.item()`` 等 device-to-host 同步。
    """
    if max_context_len < SPLIT_K_MIN_CONTEXT or batch <= 0 or num_q_heads <= 0:
        return 1
    if sm_count is None:
        sm_count = _sm_count(torch.cuda.current_device())
    target = math.ceil(sm_count / (batch * num_q_heads))
    max_by_context = max(1, max_context_len // 256)
    return max(1, min(target, max_by_context, MAX_QUANTIZED_DECODE_SPLITS))
