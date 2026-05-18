---
paths:
  - "myvllm/engine/block_manager.py"
  - "myvllm/engine/eviction.py"
  - "myvllm/engine/kv_backend.py"
  - "myvllm/engine/kv_layout.py"
  - "myvllm/engine/scheduler.py"
  - "myvllm/engine/sequence.py"
  - "operators/kv_cache/**/*.py"
  - "operators/mini_flash_attention/triton/paged_decode_int8*.py"
  - "tests/engine/kv_cache/**/*.py"
  - "tests/benchmarks/test_prefix_reuse_int8.py"
  - "tests/benchmarks/test_eviction_*.py"
  - "tests/benchmarks/test_kv_*.py"
---

# KV Cache 与分页生命周期规则

## 不变式

- 8-bit KV 是在线 per-token-per-KV-head **symmetric、scale-only**：payload 为 signed
  `torch.int8`（FP8 档为 `torch.float8_e4m3fn`），缩放页是每 (token, kv_head) 一个
  `float32`，**没有零点**。payload 与缩放页按 **同一层 + 同一物理块索引** 绑定，
  分配、共享、复用、回收必须同生命周期，不允许其中一半先被回收或被别的序列改写。
  INT8 数学为 `scale = max(absmax/127, 1e-6)`、
  `payload = clamp(floor(x/scale + 0.5), -128, 127)`；FP8 的分母与钳位边界取
  `torch.finfo(torch.float8_e4m3fn).max`，转换前钳位是防 NaN 的必要条件。除法走
  `div.rn.f32`；INT8 的 Triton/原生 CUDA 写侧与 PyTorch oracle 必须逐位相等
  （`tests/kernels/test_store_kvcache_int8.py`、`operators/kv_cache/test.py`），FP8 按反量化
  容差、最大 1 ULP 与不一致比例上限三重断言，不能声称逐位相等。原生 CUDA 只实现 INT8，
  FP8 显式走 Triton；生产 backend 固定用 Triton，不因 CUDA 不可用而静默切换。退役的
  非对称 uint8 契约只在 `benchmarks/kv_quant_error.py` 里作误差基线保留一份冻结实现，
  不得再进任何执行路径。
- scale folding 只落在 decode 与 split-K decode（`BM=1`，K 侧 `BN×D` 次乘降到 `BN` 次）；
  prefill 的 `BM=128` 下折叠与 tile 内反量化打平，**不做**折叠。改这两处 kernel 时
  按 spec §2.6 的判据重新算，不要凭"folding 总是更快"迁移。
- `kvcache_block_size` 默认 16（对齐 vLLM 上游默认粒度），合法值要求 2 的幂且 `>= 16`，
  `myvllm/config.py` 的 `__post_init__` 有断言。这个下界与幂次约束来自 Triton tile
  对齐（`BLOCK_N = min(64, block_size)` 的动态推导前提），不是任意数字；
  局部代码不得绕过断言用不满足该约束的粒度切块。历史上 256 曾是唯一合法值，
  原因是 prefill kernel（现 `operators/mini_flash_attention/triton/prefill.py`）的固定 tile
  常量而非物理布局本身，见
  `.superpowers/specs/2026-07-28-kvcache-block-size-16-design.md`。
- 驱逐分数来自 per-token-head 8-bit 融合写入核旁挂统计，因此
  `kv_eviction_budget_tokens` 只在 INT8/FP8 KV、`tp=1`、非投机解码下可用
  （`config.py` 的 `__post_init__`）。新增驱逐能力前先确认这些前置断言是否仍成立。
- `kvcache_dtype` 的规范名是 `fp16` / `int8_per_token_head` / `fp8_per_token_head`，
  `"int8"` 是 `int8_per_token_head` 的输入别名（历史复现命令要继续可用）。规范化与
  分派的唯一事实源是 `myvllm/engine/kv_quant.py` 的 `KVQuantMode`；**任何地方都不要
  再写 `kvcache_dtype == "int8"` 这类字符串判路径**。FP8 的布局、Triton 写入与分页
  prefill/decode/split-K 回读均已实现；原生 CUDA 只支持 INT8，FP8 请求 CUDA 必须显式
  报错，生产 backend 不因 CUDA 路径不可用而静默切换。
- 新鲜 prefill 有意走原精度 KV；INT8/FP8 回读只覆盖 decode、prefix hit 与 chunked prefill。

## 改动后必须显式验证

- payload 与缩放页同分配、同共享、同回收；
- 共享块解引用不会提前回收，引用计数归零前不进空闲队列；
- 独占块回收后重新分配会清理旧元数据（缩放因子、分数、hash 注册）；
- block table、retained length、slot mapping 与 kernel 长度参数三者一致；
- hash 注册与 `eviction_dirty` 等状态不会产生陈旧前缀命中——
  被驱逐过的序列前缀不得再被当作可复用前缀命中。

对应测试入口：`tests/engine/kv_cache/` 下的 `test_block_manager_prefix.py`、
`test_block_manager_evict.py`、`test_retained_tokens.py`、`test_eviction_policy.py`
与 `e2e/test_eviction.py`，以及 `tests/benchmarks/test_prefix_reuse_int8.py`。
改动分页语义时这几个应作为一组回归跑，不要只跑最近改的那个。

## 归属边界

nano-vLLM 原有的前缀哈希、引用计数、空闲队列不是本项目增量。
描述改动时只认领实际新增部分（8-bit payload 与缩放页的同索引绑定、块级 PagedEviction、分数统计等）。
