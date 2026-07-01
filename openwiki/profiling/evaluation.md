---
type: 质量评测
title: 性能优化的质量门禁
description: 区分 fresh 与真实 scale-only INT8/FP8 KV 消费路径的 PPL、logits 保真度、lm-eval recovery 与 adapter parity，作为性能分析结果的有效性护栏。
tags: [evaluation, profiling, w8a8, fidelity, lm-eval]
---

# Performance Optimization 的 Quality Gate

本节属于 `profiling/` 的**质量侧**：任何性能优化在宣称有效之前，必须先通过 correctness / quality 门禁。它与 `benchmarks.md` 的 performance profiling 构成闭环：

```text
                 Optimization
                      │
             ┌────────┴────────┐
             ↓                 ↓
       Performance          Quality
        Profiling             Gate
             │                 │
       TTFT / TPOT        PPL / KL
       Throughput         Recovery
             └────────┬────────┘
                      ↓
                Valid result
```

性能数字必须在质量不劣化的前提下才有意义；质量评测也必须在正确的执行路径下才有意义。

## 路径区分

质量评测必须区分测到的路径。`LLMEngine.forward_logits()` 整段 fresh prefill 会读取 raw FP K/V，**不测 8-bit KV 读取误差**；`forward_logits_chunked()` 通过分页 block table 让后续块读取已量化 KV，才是 INT8/FP8 KV 消费口径。`benchmarks/eval_harness.py` 为两者分别建模，报告中不可混称。当前 INT8 是 signed `torch.int8`、FP8 是 `torch.float8_e4m3fn`，两者均使用逐 token、逐 KV head 的 FP32 scale；旧 asymmetric `uint8` 结果不得冒充当前质量门禁。布局与读取路径见[分页 KV Cache](../architecture/kv-cache.md)。

## 评测族

| 评测 | 入口 | 目的与边界 |
|---|---|---|
| PPL | `benchmarks/eval_harness.py`、`scripts/eval_w8a8.py` | 语言建模损失；注明 fresh 或 chunked KV 路径，并标明 `w8a8_int8`/`w8a8_fp8` |
| logits fidelity | `scripts/eval_fidelity.py`、`benchmarks/fidelity_gate.py` | FP 与正式 compressed-tensors W8A8 logits 的 top-1、KL、finite 护栏；不是下游质量终判 |
| recovery | `scripts/eval_recovery.py`、`benchmarks/lm_eval_adapter.py` | lm-evaluation-harness 进程内适配真实引擎，对 FP 基线与 W8A8 独立子进程比较 |
| adapter parity | `scripts/eval_adapter_parity.py` | 验证适配器和 HF 对照后端的一致性 |

`benchmarks/lm_eval_adapter.py` 的 `loglikelihood` 将 context 与 continuation 联合分词，确保 continuation 不被 tokenizer 边界吞掉；按模型最大长度从左截断 context，并取每个 continuation 对应的正确 logits 预测行评分。`generate_until` 先按 generation 参数分组批量生成，在多个 stop 字符串中按最早出现位置截断，再将结果恢复为原请求顺序。它们是适配器语义，修改时应由 `tests/evals/test_lm_eval_adapter.py` 验证。

## 结果可回放要求

`benchmarks/protocol.py` 规定正式结果应包含运行身份、命令/环境、数据指纹与清晰的真实路径标记；子进程 stdout 使用协议化输出，结果/manifest 采用原子写入，避免半份结果成为事实源。采样限制、未测项和无 GPU 情形必须在报告中标注；没有 `results/` 实测佐证的数字一律写明“未覆盖”，不得补成结论或按相邻配置外推。尤其 fresh PPL 不能作为 8-bit KV **读取**质量的证明；只有 chunked 路径覆盖这一误差源。`results/system/w8a8-fp8/report.md` 已在指定 RTX 4070 SUPER、Qwen3-4B、FP16 KV 与样本条件下覆盖 GSM8K，但 HellaSwag、FP8 长上下文 needle 和 FP8 权重 × INT8 KV 组合未覆盖；不得把“该样本未见可见塌陷”外推成通用无损。`results/kv-cache/scale-only-contract/report.md` 是当前 scale-only INT8/FP8 的实测证据，并明确限制了样本、长度、失败格和不能外推的结论；引用其中数字时必须携带这些边界。

## 事实源关系

结果目录是支持性实测证据，优先于 README 描述，但不高于确认 spec 或本次任务要求。上游 HF、FlashAttention 或 llm-eval 是基线/适配目标，不是本仓库实现的能力归属。

## 常用验证

```bash
uv run pytest tests/evals -q
uv run pytest tests/benchmarks/test_fidelity_gate.py tests/benchmarks/test_protocol.py -q
```
