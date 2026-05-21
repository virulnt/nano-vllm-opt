# 文件

- [AsyncLLMEngine 线程、流与取消生命周期](async.md) - 说明同步 LLMEngine 如何安全桥接为 asyncio 流、处理取消、线程故障和关闭时的 KV 回收。
- [Prefill Decode 分离原型与 KV 传输边界](pd.md) - 说明 PDEngine 的双进程 worker、独立分页 KV payload、IPC 确认和与主引擎不共享的状态。
- [N-gram 与 EAGLE-3 投机解码](speculative.md) - 描述 N-gram 的调度器侧提案、EAGLE-3 的 worker 侧有状态提案、共享拒绝验证规则、draft KV 生命周期与当前正确性和性能证据边界。
