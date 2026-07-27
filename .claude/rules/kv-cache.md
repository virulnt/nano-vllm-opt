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

- INT8/FP8 共享 scale-only 存储契约：payload 与每 token、每 KV head 的单个 `float32`
  scale 按同一层和同一物理块索引绑定，无零点，分配、共享、复用和回收同生命周期。
- INT8 是对称整数 payload，FP8 是缩放后的 E4M3FN payload；不得合并为一种量化数学。
  非有限输入必须收敛到有限 payload/scale，不能污染驱逐分数。
- `kvcache_block_size` 必须为不小于 16 的 2 次幂；Qwen3.5 的原精度 KV + `flash_attn`
  还要求 256 的倍数，FP8 KV + `triton` / `cuda` 固定 16。局部代码不得绕过 `myvllm/preflight.py`
  的断言。
- hybrid state checkpoint（GPU 池 + 可选 CPU 层）按内容哈希寻址，`hybrid_swap` 的主机池按
  `(seq_id, generation)` 绑定请求；两者是互不借用的预算，可以同时开启。
  `hybrid_state_cache_interval` 必须是 `kvcache_block_size` 的整数倍。两条路径都可与
  CUDA graph 共存：异步传输必须排在 graph capture 之外（`hybrid/offload.py` 与
  `hybrid/swap.py` 入口断言），restore 的消费者经 compute-stream event dependency 保证
  可见性；capture 传给 FLA 的 `cu_seqlens_q` 必须由 `CUDAGraphManager` 持有至 graph 销毁，
  默认开启 graph，非精确 bucket 仍必须 eager。
- `hybrid_swap` 与 prefix cache 正交：换出对共享块只减本请求引用并保留 hash；换回按链式
  hash 复用仍驻留且 `token_ids` 一致的块（`plan_swap_restore`）。全命中 chunk 跳过 H2D；部分
  命中 chunk 只把连续 miss 区间搬到 staging 前部再 scatter 回 KV，落地后以冻结的链式 hash 重新注册
  （已有 canonical 则合并）；GDN state 一律从 swap 快照精确恢复，
  不走 prefix 检查点。`swapping_out` / `restoring` 队列计入 GDN active slot 持有者。
- `hybrid_swap_max_checkpoints=None` 由 preflight 按 host 页几何解析为 n*+1（`auto_max_checkpoints`），
  使 lease 永不先于 host 页耗尽；runtime 构造 manager 后校验页大小与 GDN 字节与推导一致。
- `preemption_watermark`（默认开）：准入与换回要求给每个活动请求（running、restoring、已持块的
  分块 prefill）及候选留出再长 `block_size` 个 token 的块（`Scheduler._headroom`），活动集合为空时
  豁免以保活性；hybrid_swap 下每步 decode 前按「本步 + 下一步」的确定需求从队尾提前换出
  （`_proactive_swap_out`，不抢最后一条 running），反应式抢占与「让位给在途换出」保留为安全网。
- KV Prefix Cache 与 GDN GPU 检查点的淘汰默认都是 LRU；ARC 只在显式配置时启用。
- KV Prefix Cache 的 ARC（`kv/prefix_cache.py`）把物理所有权事件与内容访问分开：每次取块
  （纯空块或淘汰）都做 admission，ghost 命中先调 `target_t1` 再按新目标选 victim 并进
  `T2_active`；前缀命中无论块在空闲池还是仍被持有（`BlockManager` 调 `touch`）都晋升 T2；
  hash 未知的块先记 `T1_active`，`_register_block` 经 `on_register` 补 admission；
  duplicate merge 与 swap 回滚走 `claim`，只取回所有权、保留原分区、不计访问。
  `can_allocate` 等容量预检查对策略无副作用。
- GDN checkpoint 的 replacement（`hybrid/cache_policy.py`）两段式：`plan_admission` 只读，
  owner 取得物理 slot 后 `apply_admission` 一次提交，全 pin 的 reserve 失败不留策略副作用。
  `reserve` 对已发布的同 hash 计一次命中后返回 -1，对已有 pending save 的同 hash 直接返回
  -1；检查点边界无法 preview canonical hash 时显式报错，不静默跳过。
- `hybrid_state_materialization="in_kernel"`（默认 `step_end`）：非收尾 prefill 步长先向下取整到 64 的倍数保持导出网格对齐；前向中途导出点须满足
  `p % block_size == 0` 且 `(p - 本步起点) % 64 == 0`，没有合法点时照旧截断走步末保存；含导出点的行
  结束本步 prefill 准入。导出点只写 GPU（不做 CPU 直写），与步末点按 fork > tail > decode > interval
  排序预留；`settle` 先校验全部导出点再发布，任一不符整批 abort 后报错，`drop` 回收全部未发布槽位。
  导出 kernel 复刻 FLA 0.5.2，版本或派发路径不符时显式报错。
- GDN active slot 默认在新分配时清零；`reserve_slot` 与 `slot_ids_for_with_new` 的
  `overwritten_ids` 跳过清零，调用方必须在任何前向读取前整片覆盖，且覆盖写入排在
  compute stream 之后。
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
block table/slot mapping/长度一致性，以及被驱逐的前缀不会被错误复用；改 ARC 时另验证
所有权事件不改分区、`T1_active`/`T2_active`/未识别集合随块回池清空不泄漏、L1/L2 不超过容量。