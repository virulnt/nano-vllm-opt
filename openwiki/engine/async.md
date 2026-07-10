---
type: 异步引擎
title: AsyncLLMEngine 线程、流与取消生命周期
description: 说明同步 LLMEngine 如何安全桥接为 asyncio 流、处理取消、线程故障和关闭时的 KV 回收。
tags: [engine, async, streaming]
---

# AsyncLLMEngine 线程、流与取消生命周期

`AsyncLLMEngine` 不让多个 asyncio task 同时修改同步引擎。构造器启动专用 daemon thread，在该线程内创建 `LLMEngine`；命令经线程安全 `queue.Queue` 进入，结果经调用方 event loop 的 `call_soon_threadsafe` 回到每个 `asyncio.Queue`。

```mermaid
sequenceDiagram
    participant User as asyncio 调用方
    participant Async as AsyncLLMEngine
    participant Thread as 引擎线程
    participant Sync as LLMEngine
    User->>Async: generate
    Async->>Thread: add Sequence
    Thread->>Sync: scheduler add 和 step
    Sync-->>Thread: token delta
    Thread-->>Async: thread-safe queue put
    Async-->>User: StreamDelta
    User->>Async: close 或取消
    Async->>Thread: abort seq id
    Thread->>Sync: deallocate
```

`generate()` 将字符串 tokenize 或将 token 序列转为 `int`，注册 `(asyncio.Queue,event_loop)`，然后逐增量重新 decode。它会暂扣 UTF-8 不完整尾字节，避免输出 U+FFFD。客户端提前关闭 generator 的 `finally` 必送 `abort`，由 `Scheduler.abort()` 回收块。

引擎线程是运行状态唯一写入者：启动失败向构造器重抛；线程异常会向所有活跃 stream 注入异常；event loop 已关闭会 abort 对应 sequence；`shutdown()` 幂等地停止线程、通知在飞请求并关闭底层 engine。已 shutdown 或线程死亡的请求立即 `RuntimeError`，不允许永久等待。

投机请求允许 `temperature=0`。底层 `rejection_verify()` 对贪心采用确定性逐行 argmax 比较：首次不一致时提交此前匹配前缀和 target token，全部一致时附加 bonus token，因此投机与非投机贪心输出必须逐 token 一致。该性质由条件性 GPU 测试覆盖；它是正确性契约，不是性能结论。

当前测试树未包含 `tests/engine/test_async_engine.py`；不要把该命令当作可执行验证。异步实现在当前树中亦未找到可由 `*async*.py` 直接定位的聚焦测试，因此修改 `AsyncLLMEngine` 前应先补足取消、线程故障、关闭和块回收的可复现测试，再执行相应测试文件。同步调度与块回收的现有窄回归见[引擎执行](../architecture/engine.md)。