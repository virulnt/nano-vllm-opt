# 文件

- [Performance Profiling 与 Benchmark 方法](benchmarks.md) - 按算子 → 引擎 → 端到端三层组织性能测量、归因与结果解释，并说明 serving 并发阶梯如何区分完成并发、零抢占驻留容量与理论 KV 容量。
- [Performance Optimization 的 Quality Gate](evaluation.md) - 区分 fresh 与真实 scale-only INT8/FP8 KV 消费路径的 PPL、logits 保真度、lm-eval recovery 与 adapter parity，作为性能分析结果的有效性护栏。
