"""三档 KV 注意力的显存流量字节账与计时工具。

字节账是结果文档「字节账」一节的**唯一实现**：文档里的推导直接引用本模块的函数，
避免表格里的理论值与代码各算各的。口径三条：

1. 只计 KV 流量。q 与输出各只有 `batch × num_q_heads × head_dim` 个元素，
   相对整段 KV 低三个数量级以上，不计入（在报告里注明，不假装它是零）。
2. 「一个槽位」= 一个 (K 或 V, token, kv_head) 向量，长度为 head_dim。
   故槽位数 = 2 × token 数 × num_kv_heads。
3. 甲/丙只有读；乙额外有一次临时 FP16 KV 的写与读，三段都计入总流量——
   这正是「独立反量化」相对「消费端融合」的代价所在。

峰值带宽取本机 RTX 4070 SUPER 的理论值：21 Gbps × 192 bit / 8 = 504 GB/s。
"""

import torch

PEAK_GB_S = 504.0
GPU_NAME = "RTX 4070 SUPER"


def num_slots(num_tokens: int, num_kv_heads: int) -> int:
    """(K 或 V, token, kv_head) 三元组的个数。"""
    return 2 * num_tokens * num_kv_heads


def fp16_read_bytes(slots: int, head_dim: int, itemsize: int = 2) -> int:
    """甲档：读一遍模型 dtype 的 KV payload。"""
    return slots * head_dim * itemsize


def int8_read_bytes(slots: int, head_dim: int, itemsize: int = 2) -> int:
    """丙档：读一遍 uint8 payload 加同槽位的 [scale, zero] 两个模型 dtype 值。"""
    return slots * (head_dim + 2 * itemsize)


def dequant_traffic_bytes(
    materialized_slots: int, attended_slots: int, head_dim: int, itemsize: int = 2
) -> int:
    """乙档：物化段（读 uint8+qparams、写 FP16）加注意力段（读 FP16）。

    materialized_slots 按块表整表算，可能大于真正参与注意力的 attended_slots
    （块表尾部 padding 与未满的尾块）——这是朴素实现的真实代价，不予扣除。
    """
    read_quantized = int8_read_bytes(materialized_slots, head_dim, itemsize)
    write_fp16 = fp16_read_bytes(materialized_slots, head_dim, itemsize)
    read_fp16 = fp16_read_bytes(attended_slots, head_dim, itemsize)
    return read_quantized + write_fp16 + read_fp16


def l2_bytes() -> int:
    return torch.cuda.get_device_properties(0).L2_cache_size


def is_l2_resident(working_set_bytes: int, factor: float = 2.0) -> bool:
    """工作集小到能整份留在 L2 时，重复调用测出的是缓存带宽而非显存带宽。

    本卡 L2 有 48 MiB：batch=1、2K 上下文的整段 KV 只有 8 MiB，反复调用几乎不碰
    显存，算出来的 GB/s 会轻松越过理论峰值。这类格子必须标出来，不能当带宽利用率报。
    """
    return working_set_bytes < factor * l2_bytes()


def achieved_gb_s(nbytes: int, ms: float) -> float:
    """实测等效带宽（GB/s，十进制 G）。"""
    return nbytes / (ms * 1e-3) / 1e9


def peak_pct(gb_s: float) -> float:
    return gb_s / PEAK_GB_S * 100.0


def bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    """CUDA event 计时的单次调用耗时（ms）。"""
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_ms_repeats(fn, repeats: int = 5, warmup: int = 5, iters: int = 20) -> list[float]:
    """重复整轮计时，返回每轮的单次耗时（ms）。

    单轮均值读不出轮间离散度。权重小到接近 L2 容量的形状（如 Qwen3-4B 的
    o_proj 只有 10 MiB），轮换缓冲仍会因驻留比例波动而在轮间摆出几十个百分点，
    此时只报一个均值会把噪声写成性质。调用方据此报中位数与极差。
    """
    return [bench_ms(fn, warmup=warmup, iters=iters) for _ in range(repeats)]


def spread_pct(samples: list[float]) -> float:
    """极差占中位数的百分比，用于判断某格的测量是否可信。"""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    median = ordered[len(ordered) // 2]
    return (ordered[-1] - ordered[0]) / median * 100.0 if median else 0.0


def median(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def peak_mib(fn) -> float:
    """单次调用相对调用前的显存分配峰值增量（MiB）。"""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - before) / (1024 * 1024)


def format_bandwidth(nbytes: int, ms: float) -> tuple[float, float]:
    """返回 (GB/s, 占峰值百分比)。"""
    gb_s = achieved_gb_s(nbytes, ms)
    return gb_s, peak_pct(gb_s)
