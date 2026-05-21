---
type: 质量评测协议
title: 性能优化的质量门禁
description: 说明 PPL、逐 logits 保真度、任务 Recovery、生成对齐与 adapter parity 如何约束 W8A8、量化 KV 和性能优化结论，并区分 fresh 与 chunked 路径。
tags: [evaluation, quality-gate, ppl, fidelity, recovery]
openwiki:
  roles: [testing, workflow]
  change_kinds: [quality, evaluation]
  source_paths: [tests/benchmarks/eval_harness.py, tests/benchmarks/fidelity_gate.py, tests/benchmarks/metrics.py, tests/benchmarks/lm_eval_adapter.py]
  symbols: [compute_ppl, compute_ppl_chunked, compute_fidelity, recovery_pct, NanoVLLMLM]
  test_paths: [tests/benchmarks/test_fidelity_gate.py, tests/benchmarks/test_quality_utils.py, tests/benchmarks/test_baselines.py]
  invariants: [fresh PPL 不读取分页量化 KV，量化 KV 质量必须通过 chunked 路径测量。, fp16 存储的 logits fidelity 是回归门禁而非可对外引用的精确 KL。, 性能结论必须在相同模型工件、样本和执行路径下通过质量门禁。]
  validation_commands: [uv run pytest tests/benchmarks/test_fidelity_gate.py tests/benchmarks/test_quality_utils.py tests/benchmarks/test_baselines.py -q]
---

# 性能优化的质量门禁

性能优化只有在输出质量未发生未解释退化时才可进入[三层性能归因](benchmarks.md)。本仓库保留 PPL、逐 logits fidelity、任务 Recovery、生成 token 对齐和 lm-eval adapter；它们回答不同问题，不能用单一指标替代全部门禁，也不能把数学 oracle 的通过误写成真实 compressed-tensors W8A8 引擎已通过。

## 门禁矩阵

| 门禁 | 入口与输出 | 适用变化 | 关键边界 |
|---|---|---|---|
| PPL | `eval_harness.compute_ppl()` / `compute_ppl_chunked()` | 权重量化、KV 量化、attention consumer | fresh 整段 prefill 读取本轮原精度 K/V，不会测到量化 KV；只有 chunked 后续块真正消费分页 KV |
| 逐 logits fidelity | `fidelity_gate.compute_fidelity()`：finite ratio、mean/median/p95/max KL、top-1 agreement | W8A8 权重、量化 KV、backend 接线回归 | 子进程保存 FP16 logits，父进程 FP32 计算；适合作相对回归门禁，不是可对外引用的精确 KL |
| Recovery | `metrics.recovery_pct()`、`macro_recovery()`、`worst_task_recovery()` | lm-eval 任务分数相对 FP 基线 | 必须同任务、filter、样本和基线；`FP16=0` 返回 NaN，不能伪造百分比 |
| 生成对齐 | `output_equal()`、贪心逐 token 比较；EAGLE-3 e2e 测试 | 执行路径、采样/投机正确性 | 贪心逐 token 相等是强 correctness 探针，不等同于开放式任务质量 |
| adapter parity | `NanoVLLMLM.loglikelihood()` / `generate_until()` | lm-eval 接入与用户消费面 | BPE 边界采用联合分词；不支持 rolling PPL，`until` 在字符串层截断 |

`NanoVLLMLM` 通过真实 `LLM.forward_logits()` 和 `generate()` 接入任务框架，因此 adapter 层通过比只测 `metrics.py` 更接近用户消费面；但任务结果仍必须与结构化运行身份绑定，不能从单元测试生成性能或精度结论。

## 路径隔离：权重与 KV

```mermaid
flowchart TD
    Input["同一 token 样本"] --> Fresh["forward_logits 整段 fresh prefill"]
    Input --> Chunked["forward_logits_chunked 分块 prefill"]
    Fresh --> Weight["主要隔离权重与激活量化影响"]
    Chunked --> First["首块写入分页 KV"]
    First --> Later["后续块读取 payload 与 FP32 scale"]
    Later --> KVGate["量化 KV 的 PPL 与 logits 门禁"]
```

图示说明为何 `kvcache_dtype="int8"` 配上 fresh PPL 仍不足以证明 INT8 KV 质量：fresh attention 使用本轮原精度 K/V。对 [scale-only 分页 KV](../architecture/kv-cache.md) 的评测必须设置 `chunk_size>0`，并保持权重工件、样本和其他 Config 不变；对[正式 W8A8](../quantization/w8a8.md)则可先用 fresh 路径隔离权重轴，再用 chunked 路径验证组合影响。

## 质量门禁工作流

1. **固定身份。** 记录 FP 基线与候选的模型工件血缘、量化方案、KV dtype、attention backend、样本指纹、seed 和 revision。
2. **先做 finite/logits 探针。** 非有限位置必须由 `finite_ratio` 暴露；全非有限时 `compute_fidelity()` 返回 0 个有效位置和 NaN 指标，而不是在 reduction 中崩溃。
3. **按变化选择 fresh/chunked PPL。** 改权重/GEMM 先 fresh；改 KV store、scale 或分页 consumer 必须 chunked；跨两者则两档都跑。
4. **跑任务 Recovery 与 adapter parity。** 对公开质量结论，报告每任务绝对差、Recovery、macro 和 worst-task，不只报平均值。adapter 行为变化需验证真实 `NanoVLLMLM` 消费路径。
5. **最后关联性能。** 只有在相同候选配置通过质量门禁后，才能把[算子→引擎→端到端](benchmarks.md)的性能证据归于该优化。门禁阈值必须由 feature spec 或实验协议事先给定；源码没有统一阈值时应写“未覆盖”，不能临时发明。

RTN/SmoothQuant 测试只证明公式与 fold 行为，它们是[量化数学参考](../quantization/other-paths.md)，不是正式 W8A8 的 artifact、loader 或用户导入面验证。

## 变更导航与最小验证

- 改 PPL 位置对齐或 chunked 语义：`tests/benchmarks/eval_harness.py` 的 `compute_ppl*`，同时核对 `LLMEngine.forward_logits*`；需要真实模型时条件性运行 GPU 探针。
- 改 KL/top-1/Recovery 公式：`metrics.py`、`fidelity_gate.py`；先跑纯 CPU `test_fidelity_gate.py`。
- 改 lm-eval 对接：`lm_eval_adapter.py` 的 `encode_pair()`、`NanoVLLMLM._score()`、`generate_until()`；注意 rolling PPL 明确不支持，不能静默模拟。
- 改样本抽取或配置矩阵：从 `quality_utils.py`、`baselines.py` 开始，保持数据指纹和 FP/candidate 配对。

```bash
# CPU：质量公式、非有限值、样本与矩阵协议
uv run pytest tests/benchmarks/test_fidelity_gate.py tests/benchmarks/test_quality_utils.py tests/benchmarks/test_baselines.py -q
```

真实模型质量实验是条件性长检查：调用 `compute_ppl*`、`op_dump_logits` 或 `NanoVLLMLM` 的上层实验必须显式提供模型工件、语料/任务、输出位置和运行身份；不要把模块导入或纯函数测试当成模型门禁已经执行。

`results/` 中历史数值只在报告写明的样本、环境和路径下成立。当前工具存在不表示旧实验可直接重跑；缺少对应结构化结果或 manifest 时，任何性能/质量数字都应标为“未覆盖”。