# 代码地图

这份地图按“想回答什么问题”组织，而不是列出所有文件。建议每条路径先读入口的公开
契约，再沿调用关系进入 kernel；不要一开始就陷入 Triton tile 细节。

## 如何选择执行路径？

```text
myvllm/config.py
  → myvllm/quant/compressed_tensors.py
  → myvllm/utils/loader.py
  → myvllm/layers/linear.py / myvllm/engine/kv_backend.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| `Config.__post_init__` | 哪些组合合法？ | fail-fast、TP、eviction/speculative 互斥 |
| `inspect_quant_artifact` | W8A8 artifact 如何被认定？ | config 与 tensor header 双校验 |
| `load_model` | 权重如何严格映射？ | expected/loaded 集合与 fused shard |
| `build_kv_backend` | KV 使用哪条 consumer？ | reference 是显式 oracle，不是 fallback |

## 一次请求如何推进？

```text
myvllm/engine/llm_engine.py
  → myvllm/engine/scheduler.py
  → myvllm/engine/block_manager.py
  → myvllm/engine/model_runner.py
  → myvllm/layers/attention.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| `LLMEngine.step` | 一次循环的边界在哪里？ | schedule → run → postprocess |
| `Scheduler.schedule` | decode/prefill 如何同批？ | decode 优先、剩余 budget、抢占 |
| `ModelRunner.prepare_prefill` | prompt 如何变成 device metadata？ | prefix 检测、slot mapping、双长度口径 |
| `ModelRunner.prepare_decode` | decode slot/context 如何计算？ | position 真实、address retained |

## W8A8 如何执行？

```text
myvllm/quant/compressed_tensors.py
  → myvllm/utils/loader.py
  → myvllm/layers/linear.py
  → myvllm/kernels/triton_quant.py
  → myvllm/kernels/triton_int8_gemm.py
  → operators/fused_quant/triton/kernel.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| `_validate_quantization_config` | 当前支持哪一种 W8A8？ | W8 channel、A8 token、`lm_head` ignore |
| `QuantArtifactMetadata` | inspect/load 之间传递什么？ | tensor 名称和 shard 集合 |
| linear quant method/dispatch | 激活何时量化？ | producer-fused 与 unfused 共用 INT8 权重 |
| ModelRunner runtime metrics | 如何证明走了目标路径？ | fused/unfused call 与 token rows |

## INT8 KV 如何写入和读取？

```text
myvllm/engine/kv_layout.py
  → myvllm/engine/kv_backend.py
  → myvllm/kernels/store_kvcache_int8.py
  → operators/attention/triton/paged_decode_int8.py
  → operators/attention/triton/prefill.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| `build_kv_cache` | payload/qparams/score shape 是什么？ | K/V 维、layer/block 共索引 |
| `KVCacheBackend` | layer 与存储策略如何解耦？ | 先 store、再 read |
| `CudaInt8KVBackend.prefill` | fresh 与 prefix 如何分流？ | `block_tables is None` |
| `paged_decode_int8` | tile 内如何还原 K/V？ | `(q-zero)*scale`、online softmax |

## Prefix Block 如何共享和回收？

```text
myvllm/engine/sequence.py
  → myvllm/engine/block_manager.py
  → myvllm/engine/scheduler.py
  → myvllm/engine/model_runner.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| `BlockManager.compute_hash` | 为什么 hash 带 parent？ | 相同 token block 在不同 prefix 下 KV 不同 |
| `BlockManager.can_allocate` | 如何找最长命中？ | 不共享尾块 |
| `BlockManager.allocate` | 如何绑定共享页？ | used/free 状态和 ref count |
| `BlockManager.deallocate` | 何时归还物理页？ | ref count 归零 |

## PagedEviction 如何释放物理页？

```text
myvllm/engine/eviction.py
  → myvllm/engine/block_manager.py
  → myvllm/engine/sequence.py
  → myvllm/engine/model_runner.py
```

| 先读 | 回答 | 留意 |
| --- | --- | --- |
| eviction candidate selection | 哪些完整页可删？ | sink/recent/tail 保护 |
| `BlockManager.evict` | 删除和回收是否相同？ | evicted count 与 freed count |
| `Sequence.retained_tokens` | compact 后长度如何表示？ | 不删除真实 `token_ids` |
| `ModelRunner.prepare_decode` | 驱逐后如何避免越界？ | RoPE position 与 retained addressing 分离 |

## Correctness 从哪里开始？

| 主题 | 首选入口 |
| --- | --- |
| KV layout/bytes | `tests/engine/kv_cache/test_kv_layout.py` |
| backend dispatch | KV backend 相关测试 |
| quantize/scatter | INT8 KV store kernel tests |
| paged decode/prefill | kernel reference tests |
| Prefix Cache | block manager、prefix reuse tests |
| PagedEviction | eviction policy/lifecycle/integration tests |
| W8A8 artifact/load | compressed-tensors 和 loader tests |
| 性能 | `benchmarks/protocol.py` → 对应 benchmark → `results/` |

## 推荐阅读顺序

1. `myvllm/config.py`
2. `myvllm/engine/llm_engine.py`
3. `myvllm/engine/scheduler.py`
4. `myvllm/engine/sequence.py`
5. `myvllm/engine/block_manager.py`
6. `myvllm/engine/model_runner.py`
7. `myvllm/engine/kv_layout.py`
8. `myvllm/engine/kv_backend.py`
9. 对应 layer 与 Triton kernel
10. tests、benchmarks 和 results

先掌握 host-side 生命周期，再进入 device kernel，通常比从单个性能函数逆推全系统更快。
