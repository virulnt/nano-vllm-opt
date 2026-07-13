# 文件

- [引擎执行、调度与块大小约束](engine.md) - 说明 LLMEngine、Scheduler、Sequence 与 ModelRunner 如何推进请求、管理分页块、执行张量并行和 CUDA graph。
- [分页 KV Cache、8-bit 布局与驱逐生命周期](kv-cache.md) - 说明 FP16、scale-only 对称 INT8/FP8 分页 KV Cache 的物理布局、模式分派、融合读写、前缀共享、引用计数及块级驱逐不变式。
- [nano-vllm-opt 架构与能力边界](overview.md) - 说明 Qwen3、Qwen3.5 text-only 与 Llama 的推理引擎如何组合 compressed-tensors W8A8、分页 KV、混合状态和显式算子后端，并界定当前证据范围。
- [空闲前缀块复用与 ARC 替换](prefix-cache.md) - 说明前缀缓存如何复用完整、已哈希且引用归零的 KV 物理块，以及默认 ARC 如何通过 T1/T2 和 B1/B2 ghost 在近期性与频率之间自适应。
- [GPU Worker、传输适配与内存规划](runtime-ownership.md) - 说明同步 LLMEngine 如何以 GPUWorker 隔离设备资源，以 RuntimeClient 承接调度器传输协议，并在分配分页 KV 前预留 GDN、host-prefix 与 swap 的常驻资源。
