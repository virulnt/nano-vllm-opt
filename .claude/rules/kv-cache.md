---
paths:
  - "myvllm/config.py"
  - "myvllm/preflight.py"
  - "myvllm/engine/block_manager.py"
  - "myvllm/engine/eviction.py"
  - "myvllm/engine/hybrid_prefix.py"
  - "myvllm/engine/hybrid_prefix_offload.py"
  - "myvllm/engine/hybrid_state.py"
  - "myvllm/engine/hybrid_swap.py"
  - "myvllm/engine/prefix_cache.py"
  - "myvllm/engine/kv_backend.py"
  - "myvllm/engine/kv_layout.py"
  - "myvllm/engine/kv_quant.py"
  - "myvllm/engine/model_runner.py"
  - "myvllm/engine/scheduler.py"
  - "myvllm/engine/sequence.py"
  - "myvllm/layers/attention.py"
  - "operators/kv_cache/**/*.py"
  - "operators/mini_flash_attention/triton/paged_decode_quantized*.py"
  - "operators/mini_flash_attention/cuda/paged_decode_quantized*"
  - "tests/engine/kv_cache/**/*.py"
  - "tests/kernels/test_paged_decode_quantized*.py"
---

# KV Cache 与分页生命周期规则

- INT8/FP8 共享 scale-only 存储契约：payload 与每 token、每 KV head 的单个 `float32`
  scale 按同一层和同一物理块索引绑定，无零点，分配、共享、复用和回收同生命周期。
- INT8 是对称整数 payload，FP8 是缩放后的 E4M3FN payload；不得合并为一种量化数学。
  非有限输入必须收敛到有限 payload/scale，不能污染驱逐分数。
- `kvcache_block_size` 必须为不小于 16 的 2 次幂；Qwen3.5 的原精度 KV + `flash_attn`
  还要求 256 的倍数，FP8 KV + `triton` 固定 16。局部代码不得绕过 `myvllm/preflight.py`
  的断言。
- hybrid state checkpoint（GPU 池 + 可选 CPU 层）与 `hybrid_swap` 的主机池是两个互不借用的
  预算；`hybrid_state_cache_interval` 必须是 `kvcache_block_size` 的整数倍。两条路径都要求
  `enforce_eager=True`，CPU 层与 `hybrid_swap` 互斥。
- 新鲜 prefill 使用原精度 KV；8-bit 回读只覆盖 decode、prefix hit 和 chunked prefill。
- 不可用 backend、格式或冻结工作点必须显式报错，不能静默切换到另一实现。
- 驱逐分数页独立于 payload dtype：原精度与 INT8/FP8 KV 都按同一 `(physical_slot,
  kv_head)` 生命周期统计，只有 scale 页随量化 payload 缺席。驱逐只要求 `tp=1`，可与
  ngram/EAGLE-3 投机解码组合。组合路径必须
  保持 block-boundary draft 限长。驱逐分数按 `(physical_slot, kv_head)` 幂等覆盖：layer 0
  覆盖最近写入，后续层只累加本轮贡献；含 rejected/uncommitted draft 的开放尾块在逻辑封闭前
  不得被 hash、共享或作为驱逐候选，因此不需要 query-score transaction。`tp>1` 聚合仍未实现。
- `"int8"` 只是 `int8_per_token_head` 的输入别名；所有分派经 `KVQuantMode`，不得散落
  字符串判断。

改动后至少验证 payload/scale 的同分配同回收、共享块引用计数、复用后的元数据清理、
block table/slot mapping/长度一致性，以及被驱逐的前缀不会被错误复用。