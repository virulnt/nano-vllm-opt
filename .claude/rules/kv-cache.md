---
paths:
  - "myvllm/engine/block_manager.py"
  - "myvllm/engine/eviction.py"
  - "myvllm/engine/kv_backend.py"
  - "myvllm/engine/kv_layout.py"
  - "myvllm/engine/scheduler.py"
  - "myvllm/engine/sequence.py"
  - "operators/kv_cache/**/*.py"
  - "operators/mini_flash_attention/triton/paged_decode_quantized*.py"
  - "operators/mini_flash_attention/cuda/csrc/paged_decode_quantized*"
  - "tests/engine/kv_cache/**/*.py"
  - "tests/kernels/test_paged_decode_quantized*.py"
  - "tests/benchmarks/test_prefix_reuse_int8.py"
  - "tests/benchmarks/test_eviction_*.py"
  - "tests/benchmarks/test_kv_*.py"
---

# KV Cache 与分页生命周期规则

## 不变式

- 8-bit KV 两档共用的只是 **scale-only 存储契约**：payload 加一个 per-token-per-KV-head
  的 `float32` 缩放因子、**没有零点**，payload 与缩放页按 **同一层 + 同一物理块索引**
  绑定，分配、共享、复用、回收必须同生命周期，不允许其中一半先被回收或被别的序列改写。
  两档数学不同，不得笼统称「都是对称整数量化」：INT8（`torch.int8`）是对称均匀
  **整数**量化，绝对分辨率 `absmax/127`；FP8（`torch.float8_e4m3fn`）是缩放后的
  **浮点**表示，相对精度约 `2^-4`，且无 Inf 编码，转换前必须显式钳位。实测量化误差
  按 kind 反向：FP8 相对对称 INT8 的误差在 K 上仅 1.19×（部分重尾层反超 INT8），只在
  V 上一致地差（3.70×，前置 spec §2.3）——精度结论必须分 K/V 下，不得合并成一个比值。
  INT8 数学为 `scale = max(absmax/127, 1e-6)`、
  `payload = clamp(floor(x/scale + 0.5), -127, 127)`——下界是**逻辑量化区间**
  （`myvllm.engine.kv_quant.quant_bounds`），`-128` 是 signed int8 物理存储里不使用
  的编码（`payload_storage_bounds`，仅供诊断）；对任何有限输入两者数值上等价，
  `-128` 不可达（T3+T7 之前已如此，见 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`
  §2.2）。三处写实现（PyTorch oracle、Triton、原生 CUDA）都从 `quant_bounds` 取
  这对边界，不得各自硬编码字面量。任一 (token, kv_head) 向量的 K 或 V 含 NaN/Inf 时，
  该向量整体收敛到 `scale=1, payload=0`；启用 `score_sum` 时该无效
  `(token, kv_head)` 条目贡献 0，不能以 NaN/Inf 污染物理块的驱逐排序键（不再由任何
  wrapper 做主机同步拒绝，三实现同一定义、原生 CUDA 写核因此可被 CUDA graph 捕获）。FP8 的分母与钳位边界取
  `torch.finfo(torch.float8_e4m3fn).max`，转换前钳位是防 NaN 的必要条件，逻辑区间与
  存储区间重合，不存在 INT8 那种两个概念混淆。除法走
  `div.rn.f32`；INT8 的 Triton/原生 CUDA 写侧与 PyTorch oracle 必须逐位相等
  （`tests/kernels/test_store_kvcache_int8.py`、`operators/kv_cache/test.py`），FP8 按反量化
  容差、最大 1 ULP 与不一致比例上限三重断言，不能声称逐位相等。原生 CUDA 已接入原精度 FP16/BF16 的 scatter、fresh/paged prefill 与 paged decode，
  INT8 的写入与 decode（v1 单核 + split-K，T9/T10/T11，迁移 spec §3.6），以及 FP8
  的写入与 correctness-first decode（单核 + split-K，复用同一有限 `-1e38` LSE merge
  契约），以及 INT8/FP8 的 correctness-first 量化分页（prefix/chunked 命中）prefill；
  这些 CUDA 路径均不静默落到 Triton。FP8 路径只有算子/引擎 correctness 与 standalone
  kernel CUDA graph capture/replay 证据，未做性能或端到端结论。
  `attention_backend="cuda"` 是 `Config` 的显式可选值（`config.py` 的 `__post_init__`
  断言），默认仍是 `"triton"`；不因 CUDA 不可用/不满足 INT8 v1 冻结工作点
  （`head_dim=128/num_q_heads=32/num_kv_heads=8/block_size=16`）而静默切换到 Triton，
  一律显式报错。退役的非对称 uint8 契约只在 `benchmarks/kv_quant_error.py` 里作误差
  基线保留一份冻结实现，不得再进任何执行路径。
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
  prefill/decode/split-K 回读均已实现；原生 CUDA 支持 INT8 的写入与 split-K decode，
  以及 FP8 的写入与 correctness-first 单核/split-K decode；两档量化分页 prefill 同样
  已接入 correctness-first CUDA kernel，生产 backend 不因 CUDA 路径不完整而静默切换。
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
