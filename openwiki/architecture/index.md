# 文件

- [引擎执行、调度与块大小约束](engine.md) - 说明 LLMEngine、Scheduler、Sequence 与 ModelRunner 如何推进请求、管理分页块、执行张量并行和 CUDA graph。
- [分页 KV Cache、8-bit 布局与驱逐生命周期](kv-cache.md) - 说明 FP16、scale-only 对称 INT8/FP8 分页 KV Cache 的物理布局、模式分派、融合读写、前缀共享、引用计数及块级驱逐不变式。
- [nano-vllm-opt 架构与能力边界](overview.md) - 面向 Qwen3-4B 的 compressed-tensors W8A8 INT8/FP8、scale-only 分页 KV Cache 与显式 Triton/CUDA 推理链路总览，说明实现归属、对照来源和能力边界。
