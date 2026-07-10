# 文件

- [AsyncLLMEngine 线程、流与取消生命周期](async.md) - 说明同步 LLMEngine 如何安全桥接为 asyncio 流、处理取消、线程故障和关闭时的 KV 回收。
- [Qwen3.5 text-only 的 GDN 状态、前缀检查点与抢占恢复](hybrid-qwen35.md) - 说明 Qwen3.5 混合 attention/Gated DeltaNet 模型的独立状态池、内容寻址前缀检查点、可选 CPU 层和请求级 hybrid swap 的所有权与限制。
- [Prefill Decode 分离原型与 KV 传输边界](pd.md) - 说明 PDEngine 的双进程 worker、独立分页 KV payload、IPC 确认和与主引擎不共享的状态。
- [N-gram 与 EAGLE-3 投机解码](speculative.md) - 描述 N-gram 的调度器侧提案、EAGLE-3 的 worker 侧有状态提案、共享拒绝验证规则、draft KV 生命周期与当前正确性和性能证据边界。
