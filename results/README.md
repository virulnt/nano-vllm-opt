# Benchmark Results

本页是 `results/` 的主题导航，不是事实源——数字以各 `report.md` 正文与其引用的
`*.json` / `*.jsonl` + `*.manifest.json` 为准（见 `.claude/rules/docs-results.md`）。
`report.md` 只承担结论；原始数据与 manifest 放在同目录 `data/` 子目录或引用根 `data/`
（见下方"证据可追溯性缺口"）。不同报告的运行环境、`kvcache_block_size`、GPU 占用状态
各不相同，**跨报告不可拼表**，组内比较才有效。

Environment（默认，报告正文标注的口径优先）：
- Model: Qwen3-4B
- GPU: RTX 4070 SUPER 12GB
- KV page size: 16 tokens（当前默认；`archive/block256/` 下的历史结果例外）

## 现状总表

| Area | 问题 | 报告 | 状态 |
|---|---|---|---|
| System / Baseline | W8A8 + INT8 KV 能省多少显存、扩多少容量？ | — | 待 block=16 重跑，历史见 [archive/block256/baseline.md](archive/block256/baseline.md) |
| System / Serving | 端到端 serving（TTFT/ITL/吞吐/显存）的整体收益？ | [system/serving/report.md](system/serving/report.md) | 已覆盖（capacity + kernel attribution 部分；完整 concurrency ladder 待补） |
| System / 调度公平性 | 长 prompt 插队时，在跑请求的停顿代价有多大？ | [system/scheduler-fairness/report.md](system/scheduler-fairness/report.md) | 已覆盖 |
| KV Cache / Prefix Cache | INT8 KV 下前缀哈希命中的正确性与冷/热 TTFT | — | 待 block=16 重跑，历史见 [archive/block256/prefix-cache.md](archive/block256/prefix-cache.md) |
| KV Cache / Eviction | 显存压力下 PagedEviction 是否值得、质量代价多大？ | [kv-cache/eviction/report.md](kv-cache/eviction/report.md) | **已在 block=16 下重测（当前）** |
| Operators / Fused Quant | W8A8 误差谁主导；量化 kernel 相对 PyTorch 链的加速比 | [operators/fused-quant/attribution.md](operators/fused-quant/attribution.md)、[operators/fused-quant/report.md](operators/fused-quant/report.md) | 已覆盖（与 KV block size 无关） |
| Operators / INT8 Paged Attention | 融合分页注意力相对独立反量化基线的加速比；block=16 后 tile 参数如何重新选型 | [operators/int8-paged-attention/tile-search.md](operators/int8-paged-attention/tile-search.md) | tile 选型已覆盖；端到端加速比待重跑，历史见 [archive/block256/fused-attention.md](archive/block256/fused-attention.md) |
| Operators / Split-K Decode | 长 context、小 batch 下 split-K 相对单 kernel 的收益 | — | 已有 microbenchmark harness（`benchmarks/bench_serving.py` 等），尚未产出正式报告 |
| Operators / GEMM | 各 GEMM backend（PyTorch/Triton/CUDA/CUTLASS）对照 | — | 尚未产出正式报告 |
| Quality | GSM8K、long-context needle 的质量代价 | — | 目前分散在各报告内（如 eviction report §6），无独立汇总 |

## 目录约定

```text
results/
├── README.md                    本页：导航 + 状态
├── system/                      系统级最终效果
│   ├── serving/report.md
│   └── scheduler-fairness/report.md
├── kv-cache/                    KV 主线
│   └── eviction/
│       ├── report.md
│       └── data/                原始 JSON + manifest
├── operators/                   kernel / microbenchmark
│   ├── fused-quant/{attribution,report}.md
│   └── int8-paged-attention/tile-search.md
└── archive/block256/            历史结果（kvcache_block_size=256 时代）
    └── LEGACY.md                 归档说明，读它之前先看这个
```

一个 benchmark family 对应一份 canonical `report.md`；探索性中间产物不进本目录。
新报告固定包含：Conclusion / Setup / Results / Attribution / Quality-Correctness /
Limitations / Reproduction / Artifacts 几节，不需要的节写"不适用"及原因，不静默省略。

## 当前口径缺口（未重跑，非结论）

`kvcache_block_size` 默认值已从 256 改为 16
（`.superpowers/specs/2026-07-28-kvcache-block-size-16-design.md`），但只有
PagedEviction 和 prefill tile 选型完成了 block=16 重跑。System/baseline、
Operators/int8-paged-attention（端到端加速比）、KV Cache/prefix-cache 仍只有
`archive/block256/` 下的历史数据，尚未确认在 block=16 下是否成立——README 与简历
表述不得引用这些历史数字作为当前结论。

## 证据可追溯性缺口

部分报告引用的原始数据仍在仓库根 `data/`（`.gitignore` 锚定为 `/data/`，默认不入库），
不同于本次已入库的 `results/**/data/`。受影响：
`system/serving/report.md`（`data/perf_narrative/`、`logs/perf_narrative/`）、
`system/scheduler-fairness/report.md`（`data/mixed-batch-trace*.json`、
`data/ab-graph-round*.json`）、`operators/fused-quant/attribution.md`
（`data/activation-attribution-*.jsonl`）、`operators/fused-quant/report.md`
（`data/activation-quant-latency.jsonl`）。这些文件是否该迁入各自的 `results/**/data/`
一起入库，还是维持本地生成物，未决定。
