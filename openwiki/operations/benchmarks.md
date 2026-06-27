---
type: 性能实验
title: 性能基准、缓存实验与结果解释
description: 映射算子、引擎、KV、前缀、混合批和驱逐实验到脚本、测量口径、结果文件与测试。
tags: [benchmarks, performance, kv-cache, eviction]
---

# 性能基准、缓存实验与结果解释

`benchmarks/` 不是单一吞吐脚本，而是多个口径不同的实验族。变更前先选择测量对象，避免以微基准替代引擎端到端、以 fresh prefill 替代 INT8 KV 消费。

| 实验族 | 主要入口 | 输出/关注点 |
|---|---|---|
| 算子微基准 | `operator_replay.py`、`benchmark_activation_quant.py`、`kv_decode_kernel_bench.py` | 单 kernel 延迟、带宽、归因；需要隔离同步与输入 shape |
| KV 容量与显存 | `kv_cache_memory.py`、`kv_budget.py`、`perf_matrix.py` | block 字节、可分配页、上下文/吞吐矩阵 |
| attention tile | `prefill_tile_search.py`、`kv_cache_kernel_bench.py` | block 16 相关 tile 搜索；不得外推为任意 block size |
| 前缀与混合批 | `prefix_ttft.py`、`mixed_batch_trace.py`、`steploop.py` | prefix reuse、TTFT、decode 优先和公平性轨迹 |
| 驱逐 | `eviction_matrix.py`、`eviction_overhead.py` | score/oldest、sink/recent window、带宽与真实释放分列 |
| 长上下文/下游 | `needle_probe.py`、`eval_harness.py` | passkey、PPL 与 quality 口径，链接到[质量评测](evaluation.md) |

`results/` 中的 stage 报告只能在其明确写出的硬件、命令、样本、eager/CUDA graph 和采样条件下引用；它们不是源码契约，也不能把未实测数字补成结论。`data/`、`logs/` 是生成物，不作为文档事实源。

每份正式运行应遵守 `benchmarks/protocol.py`：记录身份和命令、隔离子进程、解析结构化 stdout、原子落盘结果/manifest。针对函数级协议、容量、驱逐和 trace 的测试在 `tests/benchmarks/`，优先跑贴近修改面的文件。

```bash
uv run pytest tests/benchmarks/test_kv_budget.py tests/benchmarks/test_kv_cache_memory.py tests/benchmarks/test_eviction_matrix.py -q
uv run pytest tests/benchmarks/test_mixed_batch_trace.py tests/benchmarks/test_operator_attribution.py tests/benchmarks/test_protocol.py -q
```