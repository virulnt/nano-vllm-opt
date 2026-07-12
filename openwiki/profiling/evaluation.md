---
type: 质量评测协议
title: 性能优化的质量门禁
description: 说明 PPL、逐 logits 保真度、任务 Recovery、生成对齐与 adapter parity 如何约束 W8A8、量化 KV 和性能优化结论，并区分 fresh 与 cache-aware 路径。
tags: [evaluation, quality-gate, ppl, fidelity, recovery]
openwiki:
  roles: [testing, workflow]
  change_kinds: [quality, evaluation]
  source_paths: [myvllm/engine/llm_engine.py, tests/benchmarks/quality_eval.py, tests/benchmarks/ppl_eval.py]
  symbols: [LLMEngine.forward_logits, LLMEngine.forward_logits_chunked, op_ppl_eval]
  test_paths: [tests/benchmarks/test_quality_eval.py, tests/benchmarks/test_ppl_eval.py]
  invariants: [fresh PPL 不读取分页量化 KV，量化 KV 质量必须通过 cache-aware 路径测量。, fp16 存储的 logits fidelity 是回归门禁而非可对外引用的精确 KL。, 性能结论必须在相同模型工件、样本和执行路径下通过质量门禁。]
---

# 性能优化的质量门禁

性能优化只有在输出质量未发生未解释退化时才可进入[冻结实验与性能证据链](benchmarks.md)。本页保留 PPL、逐 logits fidelity、任务 Recovery、生成 token 对齐和 adapter parity 的门禁口径；当前工作树提供 `tests/benchmarks/quality_eval.py` 的 GSM8K/C-Eval 任务级执行器，以及 `tests/benchmarks/ppl_eval.py` 的 fresh/cache-aware PPL 执行器和测试；逐 logits fidelity 与 lm-eval adapter 仍没有独立执行器。README 冻结批次报告了 WikiText-2 raw test 全量 297,192 个 token/578 个窗口的 PPL：BF16/FP16 KV 为 8.5065、W8A8/FP16 KV 为 8.5510、W8A8/FP8 KV 为 8.5586；这仅是该配置下的已报告质量取舍。各门禁回答不同问题，不能用单一指标替代全部门禁，也不能把数学 oracle 的通过误写成真实 compressed-tensors W8A8 引擎已通过。

## 门禁矩阵

| 门禁 | 入口与输出 | 适用变化 | 关键边界 |
|---|---|---|---|
| PPL | `tests/benchmarks/ppl_eval.py` 的 `op_ppl_eval()`；使用相同语料、模型工件和运行身份的 `fresh` 或 `cache_aware` 前向测量 | 权重量化、KV 量化、attention consumer | fresh 整段 prefill 读取本轮原精度 K/V，不会测到量化 KV；`cache_aware` 调用 `forward_logits_chunked()`，只有后续 chunk 真正消费分页 KV |
| 逐 logits fidelity | 对齐位置上的 finite ratio、KL 与 top-1 agreement | W8A8 权重、量化 KV、backend 接线回归 | 适合作相对回归门禁，不是可对外引用的精确 KL；当前工作树没有独立执行器 |
| Recovery | 同一任务、filter 和样本下相对 FP 基线的每任务、macro 与最差任务比较 | 任务级质量 | 必须保留基线与候选的配对身份；`quality_eval.py` 提供 GSM8K/C-Eval 任务测量，但不是 lm-eval adapter |
| 生成对齐 | 贪心逐 token 比较；EAGLE-3 端到端正确性测试 | 执行路径、采样/投机正确性 | 贪心逐 token 相等是强 correctness 探针，不等同于开放式任务质量 |
| adapter parity | 真实任务框架经公开 LLM 接口消费模型 | lm-eval 接入与用户消费面 | 当前工作树没有 adapter 实现；不能静默模拟 rolling PPL 或字符串截断行为 |

历史 adapter 设计通过真实 `LLM.forward_logits()` 和 `generate()` 接入任务框架，因此 adapter parity 比单独的公式检查更接近用户消费面；当前工作树没有 `NanoVLLMLM` 实现。若恢复该能力，任务结果仍必须与结构化运行身份绑定，不能从单元测试生成性能或精度结论。

## 路径隔离：权重与 KV

```mermaid
flowchart TD
    Input["同一 token 样本"] --> Fresh["forward_logits 整段 fresh prefill"]
    Input --> Chunked["forward_logits_chunked cache-aware 分块 prefill"]
    Fresh --> Weight["主要隔离权重与激活量化影响"]
    Chunked --> First["首块写入分页 KV"]
    First --> Later["后续块读取 payload 与 FP32 scale"]
    Later --> KVGate["量化 KV 的 PPL 与 logits 门禁"]
```

图示说明为何 `kvcache_dtype="int8"` 配上 fresh PPL 仍不足以证明 INT8 KV 质量：fresh attention 使用本轮原精度 K/V。对 [scale-only 分页 KV](../architecture/kv-cache.md) 的评测必须使用 `cache_aware` 且设置 `cache_chunk_size>0`，并保持权重工件、样本和其他 Config 不变；对[正式 W8A8](../quantization/w8a8.md)则可先用 fresh 路径隔离权重轴，再用 cache-aware 路径验证组合影响。

## 质量门禁工作流

1. **固定身份。** 记录 FP 基线与候选的模型工件血缘、量化方案、KV dtype、attention backend、样本指纹、seed 和 revision。
2. **先做 finite/logits 探针。** 非有限位置应单独报告；有效位置上的 KL 与 top-1 比较不得以 reduction 崩溃或伪造数值掩盖全非有限情形。
3. **按变化选择 fresh/cache-aware PPL。** 改权重/GEMM 先 fresh；改 KV store、scale 或分页 consumer 必须以 `cache_aware` 且非零 `cache_chunk_size` 测量；跨两者则两档都跑。
4. **跑任务 Recovery 与 adapter parity。** 对公开质量结论，报告每任务绝对差、Recovery、macro 和最差任务，不只报平均值。adapter 行为变化需验证真实用户消费路径。
5. **最后关联性能。** 只有在相同候选配置通过质量门禁后，才能把[冻结实验与性能证据链](benchmarks.md)中的性能证据归于该优化。门禁阈值必须由 feature spec 或实验协议事先给定；源码没有统一阈值时应写“未覆盖”，不能临时发明。

RTN/SmoothQuant 测试只证明公式与 fold 行为，它们是[量化数学参考](../quantization/other-paths.md)，不是正式 W8A8 的 artifact、loader 或用户导入面验证。

## 变更导航与验证边界

当前质量入口分为三类：`tests/benchmarks/quality_eval.py` 用真实 `LLM.generate()` 覆盖 GSM8K 与 C-Eval 的生成式任务质量，`tests/benchmarks/ppl_eval.py` 用 `LLM.forward_logits()` 或 `LLM.forward_logits_chunked()` 计算 PPL，`tests/benchmarks/test_quality_eval.py` 与 `test_ppl_eval.py` 覆盖各自协议、样本和解析逻辑；逐 logits fidelity 与 lm-eval adapter 没有现行独立执行器。不要把缺失粒度由任务分数、PPL 或旧路径静默替代。

- 改 `LLMEngine.forward_logits()` 或 `LLMEngine.forward_logits_chunked()`：先按本页 fresh/cache-aware 隔离原则审查，并运行 `uv run pytest tests/benchmarks/test_ppl_eval.py -q`；前者只隔离权重量化，后者才覆盖分页 KV 读取。
- 改生成、采样、量化权重、KV store 或 attention consumer：先运行 `uv run pytest tests/benchmarks/test_quality_eval.py tests/benchmarks/test_ppl_eval.py -q` 验证任务/PPL 协议；如需发表 GSM8K/C-Eval 或 PPL 结论，再条件性运行对应模块的 `--help` 并记录运行身份。
- 当前可执行的最小通用回归是 `uv run pytest tests -q`。真实模型质量实验仍是条件性长检查，必须显式提供模型工件、语料/任务、输出位置和运行身份。

README 的冻结批次是带配置边界的已报告质量证据，而不是当前候选的自动门禁通过证明。`benchmark/results/` 是正式批次的目标交付位置；当前可读的 `20260910-fp8-readme-v2` 目录不含完整 frozen 配置、confirmation cell、manifest 或证据索引，不能重新核验 README 数字。`docs/optimization-report.md` 仍只是历史工程材料。缺少同一候选配置的结构化结果、manifest 与完整 confirmation 交付时，新的性能/质量数字都应标为“未覆盖”。