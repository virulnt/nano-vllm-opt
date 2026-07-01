---
type: 性能实验
title: 性能剖析与基准测试方法
description: 按算子 → 引擎 → 端到端三层组织性能测量、归因与结果解释，并说明 serving 并发阶梯如何区分完成并发、零抢占驻留容量与理论 KV 容量。
tags: [profiling, benchmarks, performance, kv-cache, attribution]
openwiki:
  roles: [testing, workflow, operations]
  change_kinds: [benchmark, attribution, serving]
  source_paths: [benchmarks/protocol.py, benchmarks/bench_serving.py, benchmarks/fp8_gemm_attribution.py, benchmarks/kv_cache_memory.py]
  symbols: [op_serving_cell, _ServingProbe, format_report, max_ok_concurrency]
  test_paths: [tests/benchmarks/test_protocol.py, tests/benchmarks/test_bench_serving.py, tests/benchmarks/test_steploop.py, tests/kernels/test_fp8_gemm.py]
  invariants: [算子微基准不得直接外推为端到端收益。, 请求完成不等于请求曾同时驻留，容量必须结合抢占与最大 forward 序列数解释。]
  validation_commands: [uv run pytest tests/benchmarks/test_bench_serving.py tests/benchmarks/test_protocol.py -q]
---

# Performance Profiling 与 Benchmark 方法

`benchmarks/` 不是单一吞吐脚本，而是一组**测量对象不同、结论不可直接外推**的实验族。任何优化声称都必须经过三层验证：

```text
Optimization claim
        ↓
Operator benchmark
        ↓
Engine attribution
        ↓
End-to-end confirmation
```

违反这一链条会把 kernel 延迟提升误判为系统吞吐提升，把 fresh prefill 的 PPL 误判为 INT8 KV 消费质量，把单 batch 峰值吞吐外推到真实混批场景。

## 1. Measurement Principles

- **对象先行**：先确定测的是算子延迟、引擎调度开销、KV 容量还是端到端吞吐，再选脚本。
- **路径明确**：W8A8 INT8/FP8、FP16、INT8/FP8 KV、fresh/chunked prefill、Triton/CUDA、CUDA graph/eager 必须显式标注，不可混称。
- **复现封闭**：正式结果走 `benchmarks/protocol.py`，记录身份、命令、环境、数据指纹、原子落盘 manifest。
- **保留失败**：OOM、失败格、异常样本必须保留，不能只展示成功样本。
- **不跨批拼表**：不同硬件、commit、环境的结果不可直接合并；组间不可比时要显式说明。

## 2. Operator Profiling

测量单个算子或 kernel 的延迟、带宽、占用率与 launch 开销，回答“这个 kernel 本身有多快”。

| 测量对象 | 主要入口 | 关注点 |
|---|---|---|
| 算子归因 | `benchmarks/fp8_gemm_attribution.py`、各族 `operators/*/benchmark.py`（存在时） | 固定输入 shape 下 GEMM/attention/quant 的延迟与带宽；不得假设每族都有统一入口 |
| 激活量化 | `operators/fused_quant/benchmark.py`、`operators/fused_quant/quant_benchmark.py` | per-token 与 producer-fused 量化延迟、CUDA graph 友好性 |
| attention | `benchmarks/benchmark_prefilling.py`、`benchmarks/kv_decode_kernel_bench.py` | prefill/decode tile、INT8 paged decode |
| KV store/dequant | `benchmarks/kv_cache_kernel_bench.py`、`benchmarks/dequant_backend.py` | INT8 store、dequant 带宽、backend 对照 |
| INT8 GEMM | `benchmarks/int8_gemv_bandwidth.py` | GEMM 带宽与 M 维度 bucket |
| FP8 GEMM | `benchmarks/fp8_gemm_probe.py`、`benchmarks/fp8_gemm_attribution.py` | `scaled_mm` 与 Triton 尾声在真实 shape/M 点的可行性、延迟与选路归因 |
| W4A16 | 当前无独立 benchmark 入口 | 固定实现位于 `myvllm/layers/w4a16_triton.py`；性能结论未覆盖 |

operator 微基准必须用 warm-up、同步、子进程隔离，排除 autotune cache 冷启动和主机侧抖动。W8A8 FP8 的 `auto_probe` 会按真实 `(N,K,out_dtype)` 与 M 点测量 `scaled_mm`/Triton 候选并持久化软缓存；它只形成层级选路证据，不能替代引擎归因或端到端确认。CUDA 量化 KV 的正确性和 standalone CUDA graph capture/replay 测试也不是性能实验。

## 3. Engine Profiling

测量引擎层调度、KV 布局、前缀复用与驱逐的真实行为，回答“优化在真实请求生命周期里省了多少”。

| 测量对象 | 主要入口 | 关注点 |
|---|---|---|
| KV 容量与显存 | `benchmarks/kv_cache_memory.py`、`benchmarks/kv_budget.py`、`benchmarks/perf_matrix.py` | block 字节、可分配页数、上下文/吞吐矩阵 |
| attention tile | `benchmarks/prefill_tile_search.py` | block size 16 相关 tile 搜索；结果不得外推为任意 block size |
| 前缀与混合批 | `benchmarks/prefix_ttft.py`、`benchmarks/steploop.py` | prefix reuse、TTFT、decode 优先和公平性轨迹 |
| 驱逐 | `benchmarks/eviction_matrix.py`、`benchmarks/eviction_overhead.py` | score/oldest、sink/recent window、带宽与真实释放分列 |

引擎 profiling 必须与 `myvllm/config.py` 的 `kvcache_block_size`、`kvcache_dtype`、`kv_eviction_*` 等字段对齐；block size 不是普通调参。

## 4. End-to-End Profiling

测量用户可见指标，回答“端到端服务有没有变快/能多跑多长上下文”。

| 指标 | 主要入口 | 关注点 |
|---|---|---|
| TTFT | `benchmarks/prefix_ttft.py` | 首 token 时间，区分 fresh / prefix hit |
| TPOT / ITL | `benchmarks/steploop.py`、`benchmarks/bench_serving.py` | 每 token / 每步延迟 |
| Throughput | `benchmarks/perf_matrix.py` | tok/s，区分 eager / CUDA graph、batch size |
| Peak GPU memory | `benchmarks/kv_cache_memory.py`、`benchmarks/perf_matrix.py` | 12 GB 卡上的上下文上限 |
| 长上下文 passkey | `benchmarks/needle_probe.py` | 指定长度和样本内的检索能力，不代表通用长上下文质量 |

端到端结果必须写明硬件、CUDA/Torch/Triton 版本、commit、采样量、是否启用 CUDA graph。

### Serving 并发阶梯

`benchmarks/bench_serving.py` 是当前并发容量与用户指标的 owning 入口。每个并发格在独立子进程中构造 `LLM`，以避免进程级 process group、共享内存、KV 池预算和显存碎片跨格污染；OOM、初始化失败和 warm-up 失败会作为状态保留。`_ServingProbe` 包装 `Scheduler.schedule` 与 `preempt`，记录 `max_forward_seqs`、块使用峰值和 `preemptions`，同时 `op_serving_cell` 记录 TTFT、ITL/TPOT、输出吞吐、峰值显存及 KV 字节账。

解读时必须区分三种数：

1. **最大完成并发**：`status=ok` 的最大提交并发；调度器可通过抢占和重预填充最终完成，因此它不是容量上限。
2. **零抢占驻留证据**：`preemptions=0` 且 `max_forward_seqs` 覆盖提交请求，才支持这些请求在该次 workload 中无需容量抢占。
3. **理论容量**：`kv_tokens_capacity` 与 `workload_sequence_capacity` 来自实际 KV block 数和布局公式，用于解释边界，不替代调度观测。

普通 serving 表在重复之间清除空闲块的前缀哈希元数据，避免 prefix reuse 混入容量归因；前缀收益应由专用 `prefix_ttft` 实验说明。当前 `results/system/serving/report.md` 提供了受具体硬件、工作负载和运行状态约束的实测链条；旧报告仍含重构前 qparams 用语时，应以当前 scale-only 报告和代码解释布局，不能把旧术语恢复为运行契约。

## 5. Attribution

kernel 测得快不等于系统变快。常见归因错误：

- **microbenchmark ≠ end-to-end**：算子延迟提升会被调度、CPU 数据准备、graph 捕获抵消。
- **fresh prefill ≠ paged decode**：prefill 是 compute-bound，decode 是 memory-bound；INT8 KV 的收益主要在 decode 与 prefix hit 路径。
- **kernel speedup ≠ system speedup**：单个算子 2× 不代表 TTFT/TPOT 也 2×，更不代表吞吐 2×。
- **batch=1 ≠ mixed batch**：单请求峰值指标不能外推到真实混批。

正确的归因顺序：先确认优化路径被引擎真实走到（`tests/` 或 trace），再看该路径在端到端中的占比，最后给出端到端确认。

## 6. Benchmark Protocol

`benchmarks/protocol.py` 定义正式结果格式：

- **身份**：脚本名、commit、时间戳、GPU 型号。
- **环境**：CUDA、PyTorch、Triton、Python 版本，以及 `TORCH_COMPILE_DISABLE` 等关键环境变量。
- **命令**：完整可复现命令行。
- **数据指纹**：数据集 hash、tokenizer 设置、采样范围。
- **执行路径**：W8A8 INT8/FP8 或 BF16、INT8/FP8/FP16 KV、Triton/CUDA、eager/graph、fresh/chunked。
- **原子落盘**：stdout 结构化解析 + manifest 写入，避免半份结果成为事实源。

子进程隔离用于防止主进程显存碎片与 autotune 状态污染；warm-up 必须足够让 Triton autotune 稳定。

## 7. Result Interpretation

- `results/` 中的 stage 报告只能在其明确写出的硬件、命令、样本、eager/CUDA graph 和采样条件下引用；它们不是源码契约，也不能把未实测数字补成结论。
- `data/`、`logs/` 是生成物，不作为文档事实源。
- 没有 `results/` 实测佐证的性能数字一律写明“未覆盖”，不得按相邻配置外推。W8A8 FP8 只能引用 `results/system/w8a8-fp8/report.md` 的 FP16 KV、eager 和既定 workload 边界；CUDA 量化 KV paged prefill 后尚未重跑的 serving 格不能沿用旧“不支持”口径，也不能补写新性能结论。

## 常用验证

```bash
# 协议与函数级测试
uv run pytest tests/benchmarks/test_protocol.py tests/benchmarks/test_timing.py -q

# 容量、显存、驱逐
uv run pytest tests/benchmarks/test_kv_budget.py tests/benchmarks/test_kv_cache_memory.py tests/benchmarks/test_eviction_matrix.py -q

# Serving 并发阶梯的解析、汇总和容量语义
uv run pytest tests/benchmarks/test_bench_serving.py -q

# 步循环与用户侧时延统计
uv run pytest tests/benchmarks/test_steploop.py tests/benchmarks/test_bench_serving.py -q
```
