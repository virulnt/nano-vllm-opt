---
type: 质量评测
title: 量化保真度、PPL 与下游恢复评测协议
description: 区分 fresh 与真实 INT8 KV 消费的 PPL、logits 保真度、lm-eval recovery，并说明正式结果的可回放要求。
tags: [evaluation, w8a8, fidelity, lm-eval]
---

# 量化保真度、PPL 与下游恢复评测协议

质量评测必须区分测到的路径。`LLMEngine.forward_logits()` 整段 fresh prefill 会读取 raw FP K/V，**不测 INT8 KV 读取误差**；`forward_logits_chunked()` 通过分页 block table 让后续块读取已量化 KV，才是 INT8 KV 消费口径。`benchmarks/eval_harness.py` 为两者分别建模，报告中不可混称。

| 评测 | 入口 | 目的与边界 |
|---|---|---|
| PPL | `benchmarks/eval_harness.py`、`scripts/eval_w8a8.py` | 语言建模损失；注明 fresh 或 chunked KV 路径 |
| logits fidelity | `scripts/eval_fidelity.py`、`benchmarks/fidelity_gate.py` | FP 与真实 W8A8 logits 的 top-1、KL、finite 护栏；不是下游质量终判 |
| recovery | `scripts/eval_recovery.py`、`benchmarks/lm_eval_adapter.py` | lm-evaluation-harness 进程内适配真实引擎，对 FP 基线与 W8A8 独立子进程比较 |
| adapter parity | `scripts/eval_adapter_parity.py` | 验证适配器和 HF 对照后端的一致性 |

`benchmarks/lm_eval_adapter.py` 的 `loglikelihood` 将 context 与 continuation 联合分词，确保 continuation 不被 tokenizer 边界吞掉；按模型最大长度从左截断 context，并取每个 continuation 对应的正确 logits 预测行评分。`generate_until` 先按 generation 参数分组批量生成，在多个 stop 字符串中按最早出现位置截断，再将结果恢复为原请求顺序。它们是适配器语义，修改时应由 `tests/evals/test_lm_eval_adapter.py` 验证。

`benchmarks/protocol.py` 规定正式结果应包含运行身份、命令/环境、数据指纹与清晰的真实路径标记；子进程 stdout 使用协议化输出，结果/manifest 采用原子写入，避免半份结果成为事实源。采样限制、未测项和无 GPU 情形必须在报告中标注，不能把 `docs/project-design-report.md` 中注明未实测的占位数当成验证结论。尤其 fresh PPL 不能作为 INT8 KV **读取**质量的证明；只有 chunked 路径覆盖这一误差源。

结果目录是支持性实测证据，优先于 README 描述，但不高于确认 spec 或本次任务要求。上游 HF、FlashAttention 或 llm-eval 是基线/适配目标，不是本仓库实现的能力归属。

```bash
uv run pytest tests/evals -q
uv run pytest tests/benchmarks/test_fidelity_gate.py tests/benchmarks/test_protocol.py -q
```