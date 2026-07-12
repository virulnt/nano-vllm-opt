---
type: 性能基准协议
title: README FP8 冻结实验与性能证据链
description: 说明 README FP8 批次的冻结配置、逐格执行、正确性门禁、可审计证据交付与只读汇总；区分可发布的确认批次、快速 pilot 和局部性能诊断。
tags: [profiling, benchmark, evidence, latency, throughput]
openwiki:
  roles: [operations, testing, workflow]
  change_kinds: [performance, measurement, benchmark-protocol]
  source_paths: [benchmark/config.py, benchmark/experiments.py, benchmark/orchestrator.py, benchmark/correctness.py, benchmark/evidence.py, benchmark/summary.py, benchmark/workload.json, tests/benchmarks/ppl_eval.py]
  symbols: [FrozenBatch, arm_engine_kwargs, run_cell, run_table3_group, evaluate, validate_confirmation_frozen, ensure_evidence_index, summarize, render_tables, op_ppl_eval]
  test_paths: [tests/benchmarks/test_readme_experiments.py, tests/benchmarks/test_readme_correctness.py, tests/benchmarks/test_readme_evidence.py, tests/benchmarks/test_readme_summary.py, tests/benchmarks/test_ppl_eval.py]
  invariants: [正式 headline 只能来自 confirmation 阶段且所有证据门禁通过的冻结批次。, 每个成功 cell 必须记录 worker 回填的真实 Config，并与请求配置逐项一致。, 同一表的臂仅能在允许差异字段上不同，配对统计先在组内计算再取中位数。]
  validation_commands: [uv run pytest tests/benchmarks/test_readme_experiments.py tests/benchmarks/test_readme_correctness.py tests/benchmarks/test_readme_evidence.py tests/benchmarks/test_readme_summary.py tests/benchmarks/test_ppl_eval.py -q]
---

# README FP8 冻结实验与性能证据链

当前性能主线不再以旧的通用 serving 脚本为正本，而是由仓库内的 `benchmark/` 包定义 README FP8 批次协议：`config.py` 定义五张表（实验设置表 0、表 1/2/3、表 A）及可比较的臂；`experiments.py` 以 `pilot`、`confirmation`、`correctness`、`render` 四个命令编排；`orchestrator.py` 将冻结配置变为每一格实际引擎调用；`summary.py` 只从落盘结果重算 Markdown。它与[质量门禁](evaluation.md)共享 PPL 的 cache-aware 运行路径，并以[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)的 prefix checkpoint 与抢占恢复为表 2、表 3 的被测对象。

`README.md` 中的数字属于冻结批次 `20260910-fp8-readme-v2`，仅对表中声明的 RTX 4070 SUPER 12 GB、Qwen3.5-4B、TP=1、eager、指定权重/KV/attention/GEMM/融合栈和负载成立。`benchmark/results/readme-fp8/20260910-fp8-readme-v2/` 目前存在运行目录，但可读树未提供该批次的 `frozen.json`、confirmation cell、manifest、汇总或 evidence index；因此它不能作为本次重新核验这些数字的原始证据。保留 README 的“已报告基线”定位；新结论必须由完整 confirmation 交付物支持。

```mermaid
flowchart LR
    Frozen["frozen.json\n批次矩阵与身份"] --> Validate["validate / confirmation\n验证来源、资产与门禁"]
    Validate --> Cells["每臂每格独立 worker\n真实 Config 回填"]
    Cells --> Gate["correctness\n融合、host prefix、swap"]
    Cells --> Evidence["result + manifest + index\n可选无损拆分"]
    Gate --> Render["render\n只读汇总"]
    Evidence --> Render
    Render --> Headline["README 表格或拒绝发布"]
```

图中 `render` 不建引擎、不读模型；它只有在证据、样本、配置比较和 correctness 条件均通过时才产生 headline。

## 运行模式与发布边界

| 模式 | 命令 | 目的与输入 | 输出/发布资格 |
|---|---|---|---|
| `pilot` | `benchmark.experiments pilot` | 用明确配置快速检查流程或数量级；可用小矩阵 | 写出 cell，但不能替代正式样本量或发布证据 |
| `correctness` | `benchmark.experiments correctness` | 对正式表实际采用的臂验证接线、token 一致性和机制计数 | 写 `correctness-verdict.json`；不产生性能 headline |
| `confirmation` | `benchmark.experiments confirmation` | 读取完整 `frozen.json`，验证配置、来源快照、模型资产与 correctness 结果 | 每格独立运行；失败格也落盘；可进入严格汇总 |
| `render` | `benchmark.experiments render` | 对既有结果纯 CPU 重算 | confirmation 先校验 evidence index、样本门槛和身份；失败时删除旧派生表并拒绝新 headline |

`experiments._run_phase()` 对 `confirmation` 依次调用 `validate_confirmation_frozen()`、`verify_frozen_sources()`、`verify_frozen_assets()` 与 `verify_frozen_correctness()`，随后才展开请求。每一个非表 3 cell 经 `run_cell()` 交给独立子进程；`table3` 由 `run_table3_group()` 按组执行，因为该 trace 的各恢复档需共享同一组条件。worker 必须回填 `RESOLVED_CONFIG_FIELDS`，`check_resolved()` 会拒绝“请求参数”和真实 `Config` 不一致的成功结果。失败 cell 仍保留完整 stdout/stderr，不能从汇总前静默删去。

## 表、工作负载与可比单位

`benchmark/config.py` 是表结构的唯一事实源。它使用允许差异字段白名单：新增引擎旋钮默认必须在同一表的所有臂保持相同；若要成为消融轴，必须显式加入该表的 `allowed_diff_fields`。因此下面的“路径”而不是单个 dtype 名称才是可比较单位。

| 表 | 研究问题和臂 | 关键冻结口径 | 不可越界的解释 |
|---|---|---|---|
| 表 0 | 由 `summary._build_table0_rows()` 从冻结配置与真实 cell 汇集实验设置 | GPU/运行时、公共 FP8 stack、各表负载、KV block 与预算 | 它描述运行身份，不是性能结果 |
| 表 1 | `both_off`、`gdn_only`、`producer_only`、`both_on` 的融合 2×2 | 固定 `w8a8_fp8kv`、1024 prompt / 256 output、并发 1/8、prefix cache 关闭；正式为五个配对组 | 只允许 GDN frontend / producer 融合字段变化；TPOT 归因不能外推到 prefix 或抢占路径 |
| 表 2 | `gpu_only`、`host_sync`、`host_async` 的混合前缀 checkpoint | 最小 `workload.json` 为 2304（2048 共享前缀 + 256 尾部）、0.5 req/s、host 预算/slot/interval 显式写入；正式协议有独立 seed、时长和样本要求 | `gpu_only` 与 host 档允许真实 KV 容量不同；但 `host_sync`/`host_async` 容量必须相同。SLO goodput 不能当作最大吞吐 |
| 表 3 | `no_preempt`、`recompute`、`hybrid_swap`；同步 swap 仅 diagnostics | 最小配置为 FP8 栈、8192 context、32 decode、显式注入抢占、2 GiB host swap | `no_preempt` 没有“抢占到下一 token”观测，不能加入停顿配对统计；注入频率不代表自然负载 |
| 表 A | `bf16_fp16kv`、`w8a8_fp16kv`、`w8a8_fp8kv` 的 TPOT、容量、PPL 子协议 | 三条路径均关融合；容量、TPOT、PPL 各有独立 workload/显存预算 | FP8 路径同时改变 KV dtype、attention backend、block size 等能力矩阵字段，只能称为整条路径的取舍 |

三条 `PATHS` 均钉死 `enforce_eager=True`。这是当前冻结协议的执行边界：host checkpoint 与 `hybrid_swap` 要求 eager；而 CUDA graph Qwen3.5 hybrid decode 在注释记录的测试中存在非法访问或在某些配置下产生错误 token 的风险。不可把该批次数字与 CUDA graph 结果混算。

### 指标与统计语义

- **表 1 / 表 A TPOT：** `tpot_s` 是稳定 decode 工作点；每个并发、每个组先按相同配对键比较，再取中位数。`reduction` 是逐对降幅，`ratio` 是逐对比值，不能用两个总体中位数相除代替。
- **表 2：** worker 记录实际 executed prefill tokens、TTFT/request TPOT 分位数、SLO 通过数/总数、超时/未完成数和 goodput。SLO 未通过或未完成仍留在分母。
- **表 3：** `stall_s` 从指定 decode 抢占事件到恢复后下一 token；还记录整条 trace 的重算 token、墙钟和 `token_identical`。`hybrid_swap` 的 headline 是组内 `recompute stall / hybrid_swap stall` 的中位数，不是无抢占总耗时比。
- **表 A PPL：** `op_ppl_eval()` 在 `cache_aware` 模式调用 `LLM.forward_logits_chunked()`，首 chunk 写分页 KV、后续 chunk 读取该 KV，故可测 KV consumer 的质量影响；fresh PPL 不具备这一覆盖。窗口、token stream 和 corpus SHA 都进入数据指纹。

## 配置、状态与证据所有权

`FrozenBatch` 承载批次 ID、模型路径、全局 workload、逐表矩阵和 metadata。`build_cell_requests()` 合并路径默认值、表级 override、按臂 override，并将每格的 group、seed、并发和实际 workload 固定为 `CellRequest`；融合臂顺序可由 `arm_order_by_group` 冻结，以避免固定顺序偏差。合成 prompt 也计算数据指纹，容量表对“无请求数据”记录显式空 workload 指纹。

每一格 `result.json` 与同名 manifest 由 `write_result_document()` 写入；`summary.record_in_index()` 再登记结果路径、内容 SHA 和 frozen 指纹。严格 confirmation 汇总用 `RunManifest` 核对 revision、硬件、软件、seed、数据指纹、命令、warmup/repeats、请求配置和模型 artifact 血缘。`benchmark.evidence` 在第一次严格 render 建立不可重建的 `evidence-index.json`：后续 render 只验证，不用当前文件覆盖旧 seal。大 worker 结果可将 `records`/`timeline` 无损拆为 metadata 与分片，并保存原始 SHA、规范化对象 SHA、顺序和大小；交付限制为单文件 2 MiB、整批 25 MiB。

这条链与[质量门禁](evaluation.md)的要求相同：性能数字与质量数字必须来自同一候选路径。`docs/optimization-report.md` 是历史工程材料，不可代替 cell、manifest、frozen 配置或证据索引。

## 正确性门禁不是性能测量

`benchmark.correctness` 将机制验证与 headline 分离，并且只拿正式表将实际运行的臂作为 case：

| case | 验证的当前实现 | 失败含义 |
|---|---|---|
| `fusion` | GDN frontend 的成对臂必须逐 token 一致；producer fusion 通过模型回报的 `producer_fusion_capability` 检查两个站点是否真的接上 | producer 融合与未融合可因 FP32→FP8 和 BF16 中间张量的舍入不同而 token 不同，故该轴记录首个差异而不要求 bit-exact；不能把“输出看起来合理”当接线证明 |
| `prefix_host` | host 档必须出现 host hit 与恢复 block；`gpu_only` 不得恢复；sync/async 的 revisit 输出必须相同，三臂的 seed 输出必须相同 | host 与 GPU-only 因重算长度/归约顺序不同可记录不同 revisit 输出；这不取代逐字节传输测试 |
| `swap` | `hybrid_swap` 与诊断 `sync_swap`、`recompute` 均须与 `no_preempt` 逐 token 一致；每个 hybrid checkpoint 的 KV payload、KV scale、GDN conv、GDN recurrent 字节均必须大于零 | 少搬 FP8 scale 或任一 GDN state 可能不立即报错但会恢复错误状态；详见[混合状态的 checkpoint 一致性](../engine/hybrid-qwen35.md) |

门禁不会证明吞吐收益，也不会替代已有 kernel/engine GPU 测试；它只确认最终组合确实走了声明的路径。表 3 中 `swap_failures`、`swap_overflow_recompute` 或未触发抢占事件都使 gate 失败。

## 修改实验协议时从哪里开始

1. **增加或修改表/臂。** 先更新 `benchmark/config.py` 的 `PATHS`、臂定义、`TableSpec`、允许差异字段和最小样本数；随后核对 `benchmark/summary.py` 是否能汇总/渲染该表，必要时新增 correctness case。不要仅在 README 添加一行数字。
2. **增加引擎开关。** 将其加入 `RESOLVED_CONFIG_FIELDS`，决定它是否必须在所有臂相同；若是消融轴，精确登记允许差异字段。`check_resolved()` 和配对配置校验必须能发现默认值漂移。
3. **调整测量实现或工作负载。** 修改对应的 `tests/benchmarks/` worker，再让 `orchestrator` 记录足以重现的 workload、dataset fingerprint、warmup、repeats 与 worker 回填 Config。PPL 的改动需同时检查[质量门禁](evaluation.md)的 fresh/chunked 语义。
4. **更改证据/汇总格式。** 先在 `benchmark/evidence.py` 和 `summary.py` 维护无损/只读性质；不可手改 `readme-tables.md`。若改变 raw schema、证据索引或产物大小策略，补齐 `test_readme_evidence.py` 与 `test_readme_summary.py`。
5. **更改融合、prefix 或 swap 路径。** 除聚焦引擎测试外，修改 `benchmark/correctness.py` 所守的机制计数、token 一致性和 checkpoint 分项，避免新的执行面绕开门禁。

聚焦验证：

```bash
uv run pytest tests/benchmarks/test_readme_experiments.py tests/benchmarks/test_readme_correctness.py tests/benchmarks/test_readme_evidence.py tests/benchmarks/test_readme_summary.py tests/benchmarks/test_ppl_eval.py -q

# 仅检查一份完整冻结配置是否合法；需要本地模型、来源快照和 correctness 产物
uv run python -m benchmark.experiments validate --config benchmark/results/readme-fp8/<batch-id>/frozen.json

# 仅从已落盘批次重建表，不加载模型
uv run python -m benchmark.experiments render --batch benchmark/results/readme-fp8/<batch-id>
```

模型/GPU 的 `pilot`、`correctness`、`confirmation` 是条件性长检查；只有改动性能主张、工作负载、正式执行路径或证据协议时才运行。`benchmark/workload.json` 是 README 四张表的最小复现（每表一组、表 2 为单 seed 120 秒、PPL 截断至 20,000 token），只用于流程和量级检查，不能生成正式 headline。
