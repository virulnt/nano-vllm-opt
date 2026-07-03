# 文件

- [算子、引擎与端到端性能分析](benchmarks.md) - 说明 nano-vllm-opt 可执行性能工具的三层测量口径、TTFT/TPOT/吞吐/峰值显存归属、结果清单与从局部算子到端到端结论的归因要求。
- [性能优化的质量门禁](evaluation.md) - 说明 PPL、逐 logits 保真度、任务 Recovery、生成对齐与 adapter parity 如何约束 W8A8、量化 KV 和性能优化结论，并区分 fresh 与 chunked 路径。
