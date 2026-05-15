# 文件

- [AsyncLLMEngine 线程、流与取消生命周期](async.md) - 说明同步 LLMEngine 如何安全桥接为 asyncio 流、处理取消、线程故障和关闭时的 KV 回收。
- [Prefill Decode 分离原型与 KV 传输边界](pd.md) - 说明 PDEngine 的双进程 worker、独立分页 KV payload、IPC 确认和与主引擎不共享的状态。
- [N-gram 投机解码与 EAGLE-3 Stage A 边界](speculative.md) - 描述当前可用的 N-gram 提案与拒绝采样，并明确 EAGLE-3 仅有独立 Stage A、未接入调度器。
