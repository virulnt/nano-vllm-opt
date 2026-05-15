---
type: PD 原型
title: Prefill Decode 分离原型与 KV 传输边界
description: 说明 PDEngine 的双进程 worker、独立分页 KV payload、IPC 确认和与主引擎不共享的状态。
tags: [engine, pd, kv-cache, ipc]
---

# Prefill Decode 分离原型与 KV 传输边界

`PDEngine` 是串行 prefill/decode 双进程原型，不是主 `LLMEngine` 的分布式扩展。两个 `_PDWorkerBase` 各有模型、固定大小 FP KV cache 与 `FreeListAllocator`；它们**不共享**主引擎 `BlockManager`、prefix cache 或 INT8 驱逐分数页。

`PrefillWorker.prefill()` 为完整 prompt 分配页、运行 prefill 并采样首 token，使用 `extract_kv()` 复制 `[2,L,num_blocks,S,Hkv,D]` payload，随后立即释放自己的页。`DecodeWorker.decode()` 先为 `seq_len+1` token 预留块（prompt 加首个生成 token），把接收 payload scatter 到前 `ceil(seq_len/S)` 页；随后以 `[0]*seq_len+[first_token]` 重建 sequence，设置 `num_prompt_tokens=seq_len`、`num_cached_tokens=seq_len` 和本地块表。它先 emit prefill 已采样的 `first_token`，再持续 decode。`KVMeta` 随 payload 发送请求 id、prompt 长度、首 token 与采样停止条件。

每轮 decode 以最后 token 为输入；停止条件是 `ignore_eos=False` 且 last token 等于 `eos`，或 completion token 数达到 `max_tokens`。首次 emit 后也会立刻检查，因此首 token 可直接结束；退出循环后统一 `allocator.free_blocks(seq.block_table)`。

可选 CUDA IPC 时 prefill 必须等待 decode scatter 完成的 ack 后才能删除 payload；CPU 传输模式则先 `.cpu()` 后由 decode `.cuda()`。`PYTORCH_CUDA_ALLOC_CONF` 含 `expandable_segments:True` 时显式拒绝，因为与 CUDA IPC 不兼容。原型还强制关闭 `torch.compile`，避免小型 sampler 的环境问题；这不是主引擎性能声明。

```bash
uv run pytest tests/distributed/pd -q
```

测试覆盖 payload roundtrip、元数据、allocator、prefill/decode 一致性和 KV 大小；运行需要对应 GPU/多进程环境。