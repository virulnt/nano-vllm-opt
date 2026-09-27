"""GDN packed 预填充卷积冷 L2 对照，比较 torch 模型路径与 CUDA pool 原地写回。

运行示例（在工作区根目录，借主工作区解释器，不执行 uv sync）：
    PYTHONPATH=.:tests CUTLASS_DIR=... TORCH_EXTENSIONS_DIR=... \
        /path/to/main/.venv/bin/python -m benchmark.gdn_prefill_conv_bench
"""

from __future__ import annotations

import argparse
import statistics

import torch
import torch.nn.functional as F

from operators.recurrent.gdn.cuda import causal_conv1d_prefill_varlen


def _measure_cold_graph(fn, flush, repeats):
    # 捕获服务侧实际 GPU 操作，避免 Python 发射间隙盖过小 kernel；清 L2 不计入事件区间。
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # events 也进图：若在 host 上先 record 再 replay，小 kernel 会把 Python 发射间隙算进去。
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    with torch.cuda.graph(graph):
        start.record()
        result = fn()
        end.record()
    times = []
    for _ in range(repeats):
        flush.zero_()
        graph.replay()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    deciles = statistics.quantiles(times, n=10, method="inclusive") if len(times) > 1 else times * 9
    return (statistics.median(times), deciles[0], deciles[-1]), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512])
    parser.add_argument("--channels", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if not args.lengths or min(args.lengths) <= 0 or args.repeats <= 0:
        parser.error("benchmark lengths 和 repeats 必须为正；零长度覆盖见单测")

    torch.manual_seed(20261105)
    n, channels = len(args.lengths), args.channels
    x = torch.randn(sum(args.lengths), channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16) * 0.3
    cu = torch.tensor([0, *torch.tensor(args.lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    slots = torch.arange(n - 1, -1, -1, device="cuda", dtype=torch.int64)
    long_slots = slots.long()
    initial = torch.randn(n + 2, channels, 4, device="cuda", dtype=torch.bfloat16)
    cuda_pool, torch_pool = initial.clone(), initial.clone()
    flush = torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)

    def cuda_full_chain():
        return causal_conv1d_prefill_varlen(x, weight, cu, cuda_pool, slots)

    def torch_full_chain():
        selected = torch_pool.index_select(0, long_slots)
        outputs, states, offset = [], [], 0
        for n, length in enumerate(args.lengths):
            history = torch.cat((selected[n], x[offset:offset + length].T), -1)
            convolved = F.conv1d(history[None], weight[:, None], groups=channels)
            outputs.append(F.silu(convolved[0, :, 1:].T))
            states.append(history[:, -4:])
            offset += length
        torch_pool.index_copy_(0, long_slots, torch.stack(states))
        return torch.cat(outputs)

    # 两个 pool 的稳定终态一致；输出按 BF16 尺度比较，卷积状态须逐位一致。
    cuda_full_chain()
    torch_full_chain()
    torch.cuda.synchronize()
    torch.testing.assert_close(cuda_pool, torch_pool, atol=0, rtol=0)
    (cuda_us, cuda_p10, cuda_p90), _ = _measure_cold_graph(cuda_full_chain, flush, args.repeats)
    (torch_us, torch_p10, torch_p90), _ = _measure_cold_graph(torch_full_chain, flush, args.repeats)
    print(f"GPU={torch.cuda.get_device_name()} sm={torch.cuda.get_device_capability()} dtype=BF16")
    print(f"lengths={args.lengths} C={channels} W=4 nonzero_initial_state=True")
    print(f"cold_L2=128MiB_zero_before_each_replay timing=in_graph_external_CUDA_events median_of={args.repeats}")
    print(f"full_chain CUDA={cuda_us:.3f}us torch={torch_us:.3f}us torch/CUDA={torch_us / cuda_us:.3f}x")
    print(f"p10_p90 CUDA=[{cuda_p10:.3f},{cuda_p90:.3f}]us torch=[{torch_p10:.3f},{torch_p90:.3f}]us")
    print("CUDA=native_pool_read_write; torch=pool_index_select+torch_conv1d_silu+pool_index_copy")


if __name__ == "__main__":
    main()
