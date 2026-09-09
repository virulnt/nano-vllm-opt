---
paths:
  - "myvllm/config.py"
  - "myvllm/preflight.py"
  - "myvllm/engine/kv/*.py"
  - "myvllm/engine/hybrid/*.py"
  - "myvllm/engine/runtime_memory.py"
  - "myvllm/engine/worker.py"
  - "myvllm/engine/model_runner.py"
  - "myvllm/engine/scheduler.py"
  - "myvllm/engine/sequence.py"
  - "myvllm/layers/attention.py"
  - "operators/kv/**/*.py"
  - "operators/kv_scoring/**/*.py"
  - "operators/attention/preprocess/**/*.py"
  - "operators/attention/triton/paged_decode_quantized*.py"
  - "operators/attention/cuda/paged_decode_quantized*"
  - "tests/engine/kv_cache/**/*.py"
  - "tests/kernels/test_paged_decode_quantized*.py"
---

# KV Cache 与分页生命周期规则

`CLAUDE.md`「核心不变式」中的 scale-only 存储、block size 能力矩阵、新鲜 prefill 原精度、
CUDA graph 与异步传输约束同样适用，这里不重复。局部代码不得绕过 `myvllm/preflight.py` 的断言；
不可用的 backend、格式或冻结工作点显式报错。

## KV 存储、驱逐与前缀缓存

- INT8 是对称整数 payload，FP8 是缩放后的 E4M3FN payload，不合并为一种量化数学；非有限输入
  必须收敛到有限 payload/scale，不能污染驱逐分数。
- 所有分派经 `KVQuantMode`；`"int8"` 只是 `int8_per_token_head` 的输入别名，不散落字符串判断。
- 驱逐分数页独立于 payload dtype，按 `(physical_slot, kv_head)` 幂等覆盖（layer 0 覆盖、后续层
  累加）。驱逐只要求 `tp=1`，可与 ngram / EAGLE-3 组合，但须保持 block-boundary draft 限长；
  含未提交 draft 的开放尾块在逻辑封闭前不得被 hash、共享或作为驱逐候选。
- KV 前缀缓存与 GDN GPU 快照的淘汰默认 LRU，ARC 仅显式配置时启用。ARC（`kv/prefix_cache.py`）
  区分物理所有权事件与内容访问：取块做 admission，前缀命中（空闲或仍被持有）晋升 T2，
  duplicate merge 与 swap 回滚走 `claim`（只取回所有权、不改分区、不计访问）；`can_allocate`
  等容量预检查对策略无副作用。

## GDN 状态快照（前缀复用）

- 快照池按内容哈希寻址；`hybrid_state_cache_interval` 必须是 `kvcache_block_size` 的整数倍。
- 淘汰两段式（`hybrid/cache_policy.py`）：`plan_admission` 只读，取得物理 slot 后
  `apply_admission` 一次提交，reserve 失败不留策略副作用；边界无法 preview canonical hash 时报错。
- `hybrid_state_materialization` 的 auto 解析以 `preflight.py` 为准。`in_kernel` 导出点须满足
  `p % block_size == 0` 且 `(p - 本步起点) % 64 == 0`，只写 GPU；`settle` 先校验全部导出点再发布，
  任一不符整批 abort；导出 kernel 复刻 FLA 0.5.2，版本或派发路径不符显式报错。
- 间隔边界与 KV frontier 的停靠 / 导出结束本步 prefill 准入（刻意串行）；只停在 prompt 尾部的
  行不结束准入。
- GDN active slot 新分配时清零；经 `overwritten_ids` 跳过清零的，调用方必须在任何前向读取前
  整片覆盖，且写入排在 compute stream 之后。

## 抢占换出（`hybrid_swap`）

- 主机池按 `(seq_id, generation)` 绑定请求，与快照 CPU 层是互不借用的预算，可同时开启；
  `hybrid_swap_max_checkpoints=None` 由 preflight 解析为 n*+1，lease 不先于 host 页耗尽。
- 与前缀缓存正交：换出对共享块只减本请求引用、保留 hash；换回按链式 hash 复用仍驻留且
  `token_ids` 一致的块（`plan_swap_restore`），只搬 miss 区间，落地后重新注册；GDN 状态一律从
  swap 快照精确恢复，不走前缀快照。
- `swapping_out` / `restoring` 计入 GDN active slot 持有者（`Scheduler._active_state_holders`），
  新请求准入与换回都要求持有者数小于 `max_num_seqs`，不能只看 batch 大小。
- `preemption_watermark`（默认开）：准入余量（`Scheduler._headroom`，活动集合为空时豁免，
  best-effort 防乒乓）；hybrid_swap 下每步 decode 前从队尾提前换出（`_proactive_swap_out`，
  不抢最后一条 running）。反应式抢占与「让位给在途换出」保留为安全网。

## 改动后验证

至少验证 payload/scale 同分配同回收、共享块引用计数、复用后的元数据清理、block table /
slot mapping / 长度一致性，以及被驱逐的前缀不会被错误复用；改 ARC 时另验证所有权事件不改
分区、`T1_active` / `T2_active` / 未识别集合随块回池清空、L1/L2 不超过容量。
