---
type: 性能分析方法
title: 算子、引擎与端到端性能分析
description: 说明 nano-vllm-opt 可执行性能工具的三层测量口径、TTFT/TPOT/吞吐/峰值显存归属、结果清单与从局部算子到端到端结论的归因要求。
tags: [profiling, benchmark, latency, throughput, memory]
openwiki:
  roles: [operations, testing, workflow]
  change_kinds: [performance, measurement]
  source_paths: [tests/benchmarks/bench_serving.py, tests/benchmarks/kv_engine_scan.py, tests/benchmarks/eviction_matrix.py, tests/benchmarks/decode_qkv_fusion.py, tests/benchmarks/steploop.py, tests/benchmarks/protocol.py, tests/benchmarks/subprocess_quant.py]
  symbols: [run_with_latency, RunLatency, op_serving_cell, op_kv_tier_scan, op_eviction_matrix, write_result_document, RunManifest, WorkerRequest]
  test_paths: [tests/benchmarks/bench_serving.py, tests/benchmarks/kv_engine_scan.py, tests/benchmarks/eviction_matrix.py, tests/benchmarks/decode_qkv_fusion.py, tests/benchmarks/protocol.py, tests/benchmarks/steploop.py]
  invariants: [算子微基准不能直接外推为端到端收益。, 正式结果必须带运行身份和数据指纹并由端到端测量确认。, TTFT 和 TPOT 属于请求或引擎层观测，不是单 kernel 指标。]
  validation_commands: [uv run pytest tests/benchmarks/test_bench_serving.py tests/benchmarks/test_quality_eval.py -q]
---

# 算子、引擎与端到端性能分析

性能分析必须沿 **算子 → 引擎 → 端到端** 三层闭环。算子本地 `operators/*/test.py`（含计时报告）与 `tests/benchmarks/` 是测量入口和局部证据；当前工作树没有 `results/` 目录，因此没有可用于发布性能结论的实测产物。`docs/optimization-report.md` 只保留历史工程材料、实验条件与假设，不能替代 `results/`。任何“更快”“更省显存”的公开结论都必须关联可复核的 `results/` 实测，并具有明确环境和路径边界；不能从微基准、正确性测试、CUDA graph capture/replay 或容量公式直接推出。

```mermaid
flowchart LR
    Op["算子层：kernel 延迟与硬件效率"] --> Attr["引擎层：批次、调度与 KV 归因"]
    Attr --> E2E["端到端：TTFT、TPOT、吞吐与峰值显存"]
    E2E --> Gate["质量门禁与结果清单"]
    Gate --> Claim["可发布的性能结论"]
```

图示给出性能主张的最短证据链；任一中间层缺失时只能报告探索性观测。

## 三层测量口径

| 层级 | 应测内容 | 主要入口 | 不能回答的问题 |
|---|---|---|---|
| 算子 | kernel latency、有效内存带宽、occupancy、launch/autotune overhead；固定 dtype、shape、layout 和 backend | 各算子族 `test.py` 的计时报告；`tests/benchmarks/decode_qkv_fusion.py` 为 Qwen3 decode Q/K 前处理、RoPE 与 KV store 的生产基线/融合路径基准 | 不能回答混合批、prefix hit、抢占后的 TTFT/TPOT，也不能证明真实 consumer 采用该 kernel |
| 引擎 | batch composition、KV 容量、`Scheduler` 行为、cache hit/eviction、抢占次数、实际 backend 接线 | `tests/benchmarks/kv_engine_scan.py`（KV 三档读写扫描）与 `eviction_matrix.py`（驱逐策略矩阵）；结合[引擎执行](../architecture/engine.md)和[分页 KV](../architecture/kv-cache.md) | 不能仅凭单步归因宣称用户端吞吐或服务 SLO 改善 |
| 端到端 | TTFT、ITL/TPOT、输出吞吐、峰值 GPU 显存、成功并发与失败边界 | `tests/benchmarks/bench_serving.py`；其 `op_serving_cell()` 每格独立进程构建 `LLM` | 不能脱离数据、模型工件、warmup、重复次数和质量门禁跨报告比较 |

`bench_serving.py` 的并发阶梯同时记录 KV bytes/token、池容量、最大 forward 序列数和 preemption，因此“请求完成”不自动等于“同时驻留”。`kv_engine_scan.py` 在固定 W8A8 权重下比较 FP16、物化临时 FP16 的 dequant 对照和融合 INT8 KV 三档；`eviction_matrix.py` 用子进程分别运行 full、sliding、sink_recent、paged 四种策略。二者均保留 CUDA OOM 与调度容量断言的区别，不能全部渲染成 OOM。

## 延迟与吞吐定义

`tests/benchmarks/steploop.py` 的 `run_with_latency()` 直接驱动 `LLMEngine.add_request()`/`step()`，弥补 `generate()` 只能提供整批墙钟的限制：

- **TTFT**：请求提交到首个输出 token 的时间，属于引擎/端到端指标；受 prefill、排队、批组成和前缀命中影响。
- **ITL/TPOT**：相邻输出 token 的间隔。一步若由投机解码产生多个 token，当前口径将其均匀分配在该 step 的时间区间；这是测量约定，不是逐 token 设备时间戳。
- **稳态 TPOT**：只保留全部序列已产出首 token 后、且该 step 未混入其他序列 prefill 的间隔，避免把新请求 prefill 成本误算为 decode 成本。
- **吞吐**：`output_tok_s = output_tokens / wall_s`，分母包含 prefill；不能和只测 decode kernel 的 tokens/s 混用。
- **峰值显存**：端到端格在预热后调用 `torch.cuda.reset_peak_memory_stats()` 再测；KV 容量还需同时记录预算分子、环境占用和块数，避免把环境漂移误当量化收益。

W8A8 eager 基准必须先由 `warmup_shapes()` 覆盖实际 prefill M 和 `1..batch` 的 decode M；否则首次 Triton autotune 会污染 TTFT/TPOT。正式部署的 CUDA graph 捕获边界与 eager 不同，二者结果必须标明 `enforce_eager`，不得混算。

## 结果身份与发布门槛

`tests/benchmarks/protocol.py` 的 `write_result_document()` 将结果与同名 `.manifest.json` 成对原子写入。`RunManifest` 要求正式结果能回答 revision、GPU、驱动、Torch/Triton/CUDA 版本、seed、数据指纹、命令、warmup/repeats 和配置；缺字段的运行会降级为探索性结果。Markdown 报告应从结构化结果生成，而不是手工改数字。

`docs/optimization-report.md` 是历史工程材料，不是当前性能结论的证据锚点。当前工具可运行不等于历史数字可原样重现，也不能在缺少 `results/` 产物时将历史数字重新发布为已验证结论。性能改动发布前必须将同一模型工件、环境、命令和原始结果归档到 `results/`，并通过[质量评测门禁](evaluation.md)。

## 变更导航与最小验证

- 改延迟记账：从 `SeqRecorder.observe()`、`SeqRecorder.finalize()`、`RunLatency.summary()` 开始；实现位于 `tests/benchmarks/steploop.py`。
- 改端到端 serving 指标或并发格：从 `op_serving_cell()`、`_ServingProbe`、`format_serving_table()` 开始；实现位于 `bench_serving.py`。
- 改 KV 引擎归因：三档 KV 读写扫描从 `op_kv_tier_scan()`、`TIERS` 与 `warmup_shapes()` 开始；驱逐比较从 `op_eviction_matrix()`、`MODES` 与 `_BlockUsageProbe` 开始。两者通过 `subprocess_quant.WorkerRequest` 显式分派，原因是一个进程只能构建一个引擎实例。
- 改 Q/K 融合基准：从 `decode_qkv_fusion.make_baseline_case()` 与其生产 baseline/融合路径开始；其固定 Qwen3-4B 几何和量化误差阈值只适用于该基准。
- 改结果 schema 或正式身份：从 `write_result_document()`、`RunManifest` 开始；不要手改派生 Markdown。更新外部可引用结论时，归档的 `results/` 产物是证据来源；报告只能从该证据生成或链接，不能以 `docs/optimization-report.md` 替代。

```bash
# 静态/CPU 回归：先验证 serving 判读、质量协议与样本解析
uv run pytest tests/benchmarks/test_bench_serving.py tests/benchmarks/test_quality_eval.py -q

# 条件性 GPU/模型：先查看保留旗舰入口的参数，再显式给出结果路径
uv run python -m tests.benchmarks.bench_serving --help
uv run python -m tests.benchmarks.kv_engine_scan --help
uv run python -m tests.benchmarks.eviction_matrix --help
uv run python -m tests.benchmarks.decode_qkv_fusion --help
```

不要默认执行模型、GPU、长上下文或多进程实验：这些旗舰入口不是普通单元测试。只有当性能声明跨越相应层级时，才运行对应的算子基准、引擎归因格和端到端确认，并将结构化结果与 manifest 归档到 `results/`；缺少该产物时，结论必须标为“未覆盖”。