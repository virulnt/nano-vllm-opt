# W8A8 激活量化 kernel 基准（Triton per-token A8 vs PyTorch 算子链）

- git revision: `652be23`；GPU: NVIDIA GeForce RTX 4070 SUPER；driver 610.43.02；torch 2.8.0+cu128；triton 3.4.0
- warmup 25 / repeats 100；`kernel` 列为 `triton.testing.do_bench`（轮间不同步、每轮清 L2）
  测得的 kernel 净耗时，对应 CUDA graph replay 下的真实成本；`eager` 列为含
  Python/launch 开销的墙钟单次耗时，对应 prefill（`run_model()` 对 prefill 一律走 eager）。
- 门禁：M≥32 时 Triton 逐点必须快于旧 PyTorch 算子链（`myvllm/layers/quant.py` 已切换到
  Triton 实现，该链条只作为基准保留在 benchmark 里）。M=1/8 只报告——decode 的瓶颈在
  INT8 GEMV，不在量化 kernel。
- 原始数据（4 shape × 2 dtype × 8 个 M）：`data/activation-quant-latency.jsonl`

## 门禁结论：通过（48/48 个受门点全部更快）

| 口径 | 最小 | 中位 | 最大 |
|---|--:|--:|--:|
| kernel 加速比（M≥32，48 点） | 2.50x | 3.36x | 4.26x |
| eager 墙钟加速比（M≥32） | 1.28x | 1.67x | 10.42x |
| kernel 加速比（M=1，只报告） | 2.33x | — | 3.76x |

M=1 同样快 2.3~3.8x，但不改变 decode 的结论：decode 的瓶颈在 M=1 的 INT8 GEMV，不在
量化 kernel，不拿它当性能门。

## 抽样（M=1024，四个 shape 里最大的预填充形态）

| dtype | shape | K | kernel 加速比 | eager 加速比 |
|---|---|--:|--:|--:|
| float16 | qkv | 2560 | 2.67x | 2.17x |
| float16 | o_proj | 4096 | 2.77x | 3.32x |
| float16 | gate_up | 2560 | 2.76x | 2.28x |
| float16 | down | 9728 | 3.01x | 8.46x |
| bfloat16 | qkv | 2560 | 2.96x | 2.62x |
| bfloat16 | o_proj | 4096 | 2.94x | 3.22x |
| bfloat16 | gate_up | 2560 | 2.96x | 2.35x |
| bfloat16 | down | 9728 | 3.14x | 10.42x |

其余 M ∈ {1, 8, 32, 64, 128, 256, 512} 的完整 64 行数据见 `data/activation-quant-latency.jsonl`；
Markdown 由 `benchmarks/benchmark_activation_quant.py --report-only` 从同一份 JSONL 重新生成。

## 复现命令

```bash
python -m benchmarks.benchmark_activation_quant --config configs/benchmarks/stage3-w8a8.json
```

纯函数单测：`tests/test_benchmark_protocol.py`
