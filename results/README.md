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
| System / Baseline | W8A8 + INT8 KV 能省多少显存、扩多少容量？ | — | 待 block=16 重跑，历史见 [archive/block256/baseline.md](archive/block256/baseline.md)；其中「BF16 vs W8A8 权重、FP16 KV」那半张表已由 [system/w8a8-fp8/report.md](system/w8a8-fp8/report.md) 在 block=16 下重测，INT8 KV 列仍缺 |
| System / Serving | 端到端 serving（TTFT/ITL/吞吐/显存）的整体收益？ | [system/serving/report.md](system/serving/report.md) | 已覆盖（capacity + kernel attribution 部分；完整 concurrency ladder 待补） |
| System / Serving（cuda 消费端） | `attention_backend="cuda"`（INT8 KV）相对 `"triton"` 的端到端 TTFT/TPOT/吞吐 | [system/serving/attention-backend-cuda.md](system/serving/attention-backend-cuda.md) | concurrency∈{1,4,8}（ctx=512）的历史运行已覆盖且性能相当；INT8/FP8 CUDA paged prefill 后来的 correctness-first 实现尚未重跑 serving，因此原表 16/32 的历史“不支持”格不能代表当前能力；ctx≥2K 因默认显存预算 OOM 未覆盖 |
| System / W8A8-FP8 | FP8 权重相对 INT8 权重与 BF16，端到端差在哪、差多少？ | [system/w8a8-fp8/report.md](system/w8a8-fp8/report.md) | 已覆盖（block=16、FP16 KV、eager：单流长上下文矩阵 + 并发 ladder + GSM8K；CUDA graph、长 prompt 并发未覆盖） |
| System / 调度公平性 | 长 prompt 插队时，在跑请求的停顿代价有多大？ | [system/scheduler-fairness/report.md](system/scheduler-fairness/report.md) | 已覆盖 |
| System / Speculative | EAGLE-3 chain 模式是否达到进入引擎集成的正确性门禁？ | [system/speculative/report.md](system/speculative/report.md) | **修正 RoPE base 与特征 tap 层号后门禁通过（0.3546 对 0.35，余量薄）；Stage B 仍按指示停止** |
| KV Cache / Prefix Cache | INT8 KV 下前缀哈希命中的正确性与冷/热 TTFT | — | 待 block=16 重跑，历史见 [archive/block256/prefix-cache.md](archive/block256/prefix-cache.md) |
| KV Cache / Eviction | 显存压力下 PagedEviction 是否值得、质量代价多大？ | [kv-cache/eviction/report.md](kv-cache/eviction/report.md) | **已在 block=16 下重测（当前）** |
| KV Cache / 量化误差 | 对称 INT8 / FP8 相对现状非对称 uint8 的量化误差有多大？ | [kv-cache/quant-error/report.md](kv-cache/quant-error/report.md) | 已覆盖（契约重构 Commit 0 闸门；只测误差，不含质量与性能） |
| KV Cache / Scale-only 契约 | 对称 INT8 / FP8 的存储、算子、eager serving 与质量边界是什么？ | [kv-cache/scale-only-contract/report.md](kv-cache/scale-only-contract/report.md) | 已覆盖（Commit 10–11；质量以 FP16 KV 为基线） |
| Operators / Fused Quant | W8A8 误差谁主导；量化 kernel 相对 PyTorch 链的加速比 | [operators/fused-quant/attribution.md](operators/fused-quant/attribution.md)、[operators/fused-quant/report.md](operators/fused-quant/report.md) | 已覆盖（与 KV block size 无关） |
| Operators / INT8 Paged Attention | 融合分页注意力相对独立反量化基线的加速比；block=16 后 tile 参数如何重新选型 | [operators/int8-paged-attention/tile-search.md](operators/int8-paged-attention/tile-search.md)（prefill tile 选型）、[operators/int8-paged-attention/decode-native-cuda.md](operators/int8-paged-attention/decode-native-cuda.md)（decode 加速比，block=16）、[operators/int8-paged-attention/decision-prefill-cuda.md](operators/int8-paged-attention/decision-prefill-cuda.md)（性能导向 native CUDA prefill 的历史决策） | tile 选型与 decode 侧加速比（kernel 微基准）已在 block=16 下覆盖；后续 correctness-first CUDA paged prefill 只有算子/引擎 correctness，prefill 性能与端到端加速比均待测，历史见 [archive/block256/fused-attention.md](archive/block256/fused-attention.md) |
| Operators / Split-K Decode | 长 context、小 batch 下 split-K 相对单 kernel 的收益；Triton 与原生 CUDA 消费端谁更快 | [operators/int8-paged-attention/decode-native-cuda.md](operators/int8-paged-attention/decode-native-cuda.md) | 已覆盖 block=16 下甲/乙/丙(Triton)/丁(原生 CUDA) 四档 decode 延迟对照；端到端 serving 矩阵未覆盖 |
| Operators / GEMM | 各 GEMM backend（PyTorch/Triton/CUDA/CUTLASS）对照 | — | 尚未产出正式报告 |
| Quality | GSM8K、long-context needle 的质量代价 | [kv-cache/scale-only-contract/report.md](kv-cache/scale-only-contract/report.md)（KV 精度轴）、[system/w8a8-fp8/report.md](system/w8a8-fp8/report.md)（权重血缘轴） | 已覆盖 KV 侧 INT8 / FP8 的 FP16-KV 对照，以及权重侧 BF16 / W8A8-INT8 / W8A8-FP8 的 GSM8K；旧非对称质量对照未在本轮补跑 |

## 目录约定

```text
results/
├── README.md                    本页：导航 + 状态
├── system/                      系统级最终效果
│   ├── serving/report.md
│   ├── w8a8-fp8/report.md
│   └── scheduler-fairness/report.md
├── kv-cache/                    KV 主线
│   ├── eviction/
│   │   ├── report.md
│   ├── quant-error/report.md
│   └── scale-only-contract/report.md
├── operators/                   kernel / microbenchmark
│   ├── fused-quant/{attribution,report}.md
│   └── int8-paged-attention/tile-search.md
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

## 原始数据放哪

**`results/` 下只放 `report.md`，不放数据。** 原始 JSON/JSONL 与 manifest 一律落在仓库根
`data/`（`.gitignore` 锚定 `/data/`，是本地生成物，不入库）；报告用相对路径引用它们，
并给出可重建这些文件的复现命令——数据的权威形式是"能重跑出来"，不是"在仓库里"。

例外（历史遗留，待清理）：`kv-cache/eviction/data/` 是策略确定之前入库的，目前仍在
`results/` 下。其余报告的数据本来就在根 `data/` 与 `logs/`：
`system/serving/report.md`（`data/perf_narrative/`、`logs/perf_narrative/`）、
`system/scheduler-fairness/report.md`（`data/mixed-batch-trace*.json`、
`data/ab-graph-round*.json`）、`operators/fused-quant/attribution.md`
（`data/activation-attribution-*.jsonl`）、`operators/fused-quant/report.md`
（`data/activation-quant-latency.jsonl`）、`kv-cache/quant-error/report.md`
（`data/kv-quant-error/`）。
