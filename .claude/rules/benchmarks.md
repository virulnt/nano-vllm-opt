---
paths:
  - "benchmark/**"
  - "tests/benchmarks/**/*.py"
---

# Benchmark 规则

- `benchmark/` 是入库的编排层：`experiments.py`（`pilot` 跑全矩阵、`render` 只读结果出表）、
  `readme-4b.json`（4B 固定工作点）、`readme-9b.json`（9B 待标定模板）、`config.py`（各表的臂与配对键）、`orchestrator.py`、
  `summary.py`、`mooncake_trace.py`、`servegen_trace.py`（ServeGen 推理负载生成）。测量实现在本地 `tests/benchmarks/`，经 `WorkerRequest`
  子进程调用；改 worker 输出字段时同步改 `orchestrator.py` 与 `summary.py`。
- `render` 的输出用于更新 `README.md` 与 `docs/benchmark-details.md`；这些数字只代表其批次，
  不是当前工作树的可重跑结果。
- 结果一律经 `tests/benchmarks/protocol.py` 的 `write_result_document` 原子落盘并附 manifest
  （commit、脏文件、GPU、版本、seed、命令行、配置指纹），不另写格式。

## 测量纪律

- 区分冷启动、autotune 与稳态；warmup 里的重活也可能污染第一次计时。
- CUDA 计时正确同步，微基准用 CUDA Event；至少报中位数，有抖动补 P90/P95 与样本数。
- GEMM/GEMV 带宽测试轮换输入，避免 L2 驻留制造超峰值带宽。
- 对比固定非目标变量：模型、输入、显存池、CUDA graph、采样参数、warmup。
- OOM、失败格与异常结果保留原始证据，不只展示成功样本。

## 结论边界

- kernel 加速不等于端到端加速，须说明映射到 TTFT / TPOT / 吞吐 / 并发中的哪一项。
- 显存容量提升不等于物理页已回收；容量收益不写成吞吐收益。
- 质量评测只支持其覆盖范围；没测到的写“未覆盖”。
