# 阶段三收敛：前缀复用的 INT8 适配验证与冷/热首字延迟表

> 对应 spec：`docs/superpowers/specs/2026-07-25-stage3-prefix-reuse-convergence.md`。
> 硬件：RTX 4070 SUPER 12 GB；基座 Qwen3-4B（BF16）；W8A8 产物
> `w8a8-community/llmc-a0.8`；INT8 KV 为在线 per-token-per-KV-head asymmetric uint8。
> **环境口径**：本轮桌面会话常驻占用约 1.8 GB 显存（kwin/VS Code 等），与
> 07-24 各轮的干净环境不同——FP 权重（B0/B2）各格的 OOM 边界因此比既有证据
> 提前一档，详见第四节逐格标注。

## 〇、归属声明

机制主体为 nano-vLLM 原有：块哈希链（前缀累进哈希）、引用计数、空闲队列、
分块预填充调度、命中批次元数据装配均在 `block_manager.py` / `scheduler.py` /
`model_runner.py` 既有代码中。本项目个人增量 =

1. INT8 页与 scale/zero 的同生共死生命周期验证（payload 与 qparams 按同一
   （层，块）索引绑定，`kv_layout.py`）；
2. 命中路径的 INT8 回读（`CudaInt8KVBackend.prefill` 块表非空分支走融合
   反量化 paged prefill 核）及其质量判据（本文件第二、三节）；
3. 冷/热首字延迟量化（`benchmarks/prefix_ttft.py`，第四节）。

## 一、两条不变式（设计裁决的文档化落点）

1. **空闲队列复活**：`deallocate` 进空闲队列的块保留哈希与 `hash_to_block_id`
   映射，被重新分配前 `can_allocate` 仍可命中并从空闲队列取回
   （`block_manager.py` 66-70 与 85-88）。这是「同引擎串行两问即可测热命中」
   的前提；代价是命中率对块池压力敏感——池紧张时空闲块被回收即**静默退化为
   冷启动**（`_allocate_block` 的 `reset` 清哈希），因此第四节的热表同时记录
   实际命中块数，不许只报延迟。
2. **配置隔离**：块哈希只含 token 序列、不含 `kvcache_dtype`，但
   `hash_to_block_id` 是 `BlockManager` 实例私有、每进程单引擎单配置，跨配置
   污染在现架构下无发生路径。裁决：不为其加代码（避免过度工程），以本条 +
   `tests/test_block_manager_prefix.py` 模块注释固化前提。

## 二、T1 块管理器共享生命周期单测（纯 CPU）

`tests/test_block_manager_prefix.py`（tests/ 不入库，证据留此）：

- **共享**：两序列同 512-token 前缀 → 命中块物理编号相同、引用计数 2、
  `num_cached_tokens=512`；释放其一共享块仍在用（引用 1），双双释放后
  空闲队列复原、全部引用归零；
- **复活**：双双释放后第三个同前缀序列 `can_allocate` 命中 2 块、`allocate`
  从空闲队列取回同物理块且引用置 1；
- **失效**：3 块小池中空闲块被无关序列重新分配后，同前缀请求 `can_allocate`
  返回 0、退化为全新分配且不报错——退化安全。

```
$ .venv/bin/python -m pytest tests/test_block_manager_prefix.py -q
3 passed, 14 warnings in 2.81s
```

## 三、T2 引擎级前缀稳定性（CUDA + Qwen3-4B，B2 配置隔离 KV 量化单变量）

`tests/test_prefix_reuse_int8.py`，引擎 `quantization=None + kvcache_dtype="int8"`，
`max_model_len=2048`（12 GB 卡与桌面共享，全位置 logits 须留 util 外余量）。

**判据 1：logits 对拍（主判据）。** 同一 wikitext 平铺 1024-token 序列分别过
`forward_logits`（全新路径，读 BF16 K/V）与 `forward_logits_chunked(256)`
（块 1..3 经块表命中、读 INT8 KV），全位置比对：

| 指标 | 实测（2026-07-25，两次运行一致） | 固化阈值 |
|---|--:|--:|
| argmax 一致率 | **0.99902**（1024 个位置错 1 个） | ≥ 0.99 |
| KL 中位数（全位置） | 1.46e-8 | ≤ 1e-5 |
| KL 中位数（INT8 区，位置 ≥256） | 3.80e-9 | —（记录） |
| KL p99 / max | 3.06e-3 / 9.13e-3 | —（记录） |

阈值按 spec「实测→固化」流程定：中位数阈值 1e-5 对实测留约 3 个量级噪声
余量，同时远低于预示真实退化的尾部量级（1e-3 档）。误差集中在极少数位置的
尾部，与 B3 下游 GSM8K 100% recovery、needle 1.00 的「典型位置无损」结论一致。
两路数值本就不同（一读 BF16 一读 INT8），不以逐 token 相等为断言。

**判据 2：端到端冒烟。** 同引擎串行两问同一 1000-token prompt（greedy，16 token）：

- 首问命中 0（真冷）；第二问命中 **768 token = floor(1000/256)×256**，与整块
  粒度理论值一致；
- 热答案与冷答案**逐 token 全等**（16/16），未触发降级路径；
- 全部序列结束后 `used_block_ids` 清空（引用归零）。

```
$ .venv/bin/python -m pytest tests/test_prefix_reuse_int8.py -q
2 passed, 14 warnings in 7.83s
```

## 四、T3 冷/热首字延迟表（`benchmarks/prefix_ttft.py`）

测法：直接驱动引擎 add_request + step 循环（`benchmarks/steploop.py`，与阶段一
矩阵同口径），命中 token 数在 `block_manager.allocate` 分配瞬间抓取。冷 =
首问 doc+q1；热 = 次问 doc+q2（q2 ≠ q1，证明命中的是文档前缀而非整条 prompt）。
每格单起子进程、per-length 精确配额、eager、`gpu_memory_utilization=0.9`；
W8A8 对冷问 M / 热问 M / decode M=1 三个 Triton autotune 形状均预热。

| 配置 | 长度 | 冷 TTFT (ms) | 热 TTFT (ms) | 命中块数（实/理） | 跳过的预填充 token | 热身比（冷÷热） |
|---|---|--:|--:|:--:|--:|--:|
| B0 fp16 | 4K | OOM¹ | OOM¹ | — | — | — |
| B0 fp16 | 8K | OOM¹ | OOM¹ | — | — | — |
| B0 fp16 | 16K | OOM¹ | OOM¹ | — | — | — |
| B1 w8a8_fp16kv | 4K | 292.7 | 45.4 | 15/15 | 3,840 | **6.4×** |
| B1 w8a8_fp16kv | 8K | 831.5 | 54.6 | 31/31 | 7,936 | **15.2×** |
| B1 w8a8_fp16kv | 16K | 2,658.9 | 92.3 | 63/63 | 16,128 | **28.8×** |
| B2 bf16_int8kv | 4K | 596.0 | 64.3 | 15/15 | 3,840 | **9.3×** |
| B2 bf16_int8kv | 8K | OOM² | OOM² | — | — | — |
| B2 bf16_int8kv | 16K | OOM² | OOM² | — | — | — |
| B3 w8a8_int8kv | 4K | 280.1 | 45.9 | 15/15 | 3,840 | **6.1×** |
| B3 w8a8_int8kv | 8K | 874.7 | 79.1 | 31/31 | 7,936 | **11.1×** |
| B3 w8a8_int8kv | 16K | 3,076.7 | 134.3 | 63/63 | 16,128 | **22.9×** |

¹ B0：FP16 权重 ≈8.2 GB + 本轮桌面常驻 ≈1.8 GB 后，4K 格建池仅得 15 块
（3,840 token）< 4K prompt，调度断言失败；8K 格 5 块、16K 格建池即负。既有
07-24 证据（干净环境）中 B0 4K 可跑、8K 起 OOM——本轮 OOM 边界前移一档是
环境差异而非回归，原始 status 均为 `oom:AssertionError()`。
² B2：BF16 权重同 B0 量级，8K 格建池仅 8 块、16K 建池即负。B2 的价值在
「同显存下 KV 池 ×2」（4K 格 29 块 vs B0 的 15 块——**同为 BF16 权重，
INT8 KV 让 4K 从跑不动变为可跑**），而非扩展 FP 权重的长上下文上限。

**读数与解释：**

1. **热身比随长度递增（6×→29×）**：冷 TTFT 是整段 prefill，随长度超线性增长
   （attention O(n²) + 长 prompt 激活）；热 TTFT 只算尾部 208 个未命中 token
   的 prefill——其中对全上下文的一次 paged attention 是主要成分，增长慢得多。
   跳过的预填充 token 数 = 命中 token 数（4K 格跳过 95% 的 prompt）。
2. **命中块数 12 格全部等于理论值 floor(doc_len/256)**，无一格块池回收退化：
   串行两问间隔内空闲队列未受压（batch=1，池余量充足）。「静默退化」路径由
   T1 第三组单测覆盖，工程上真实存在、本表工作负载未触发。
3. **INT8 回读的诚实代价**：热 TTFT B3 高于 B1（16K：134.3 vs 92.3 ms；
   8K：79.1 vs 54.6 ms）——热路径读的是量化 KV，融合反量化 paged prefill 核
   比 FP16 paged 核慢；冷 TTFT 也略高（16K：3,077 vs 2,659 ms，含在线量化
   写入开销）。这是 needle/GSM8K 测不出的 per-token 量化在**性能维**的真实
   账单；换来的是 KV 池 ≈2×（同格 206 vs 98 块）。热 TTFT 绝对值仍在
   45–135 ms 交互级。
4. **B2 首列数据落地**：M1 缺口中 B2 的 TTFT 首列由本表顺带产出（4K：
   冷 596.0 / 热 64.3 ms）。
5. **简历第 3 条 Z%**：以 B3（主打配置）计，热身比 6.1×（4K）～22.9×（16K），
   即热命中把首字延迟降低 **84%（4K）～95.6%（16K）**；B1 上限 28.8×。

## 五、验收对照（spec 第四节）

1. T1（3 项）、T2（2 项）通过，运行记录见第二、三节 ✅
2. T3 表 12 格每格有数或有 OOM 标注与原因 ✅
3. 热降幅、命中块数与理论值差异（零差异）均有解释 ✅
4. 两条不变式落入第一节 ✅
5. 热身比可填简历（B3：6.1×–22.9×，TTFT 降 84%–95.6%）✅

零引擎代码改动：本阶段新增 `tests/test_block_manager_prefix.py`、
`tests/test_prefix_reuse_int8.py`、`benchmarks/prefix_ttft.py`，以及
`benchmarks/subprocess_quant.py` 注册 `prefix_ttft` 操作一处（评测协议，非引擎）。

## 复现命令

```bash
FP=~/huggingface/Qwen3-4B
W8A8=~/huggingface/w8a8-community/llmc-a0.8

# T1 / T2
.venv/bin/python -m pytest tests/test_block_manager_prefix.py -q
.venv/bin/python -m pytest tests/test_prefix_reuse_int8.py -q -s

# T3 全矩阵（4 基线 × {4K,8K,16K}，每格独立子进程）
.venv/bin/python -m benchmarks.prefix_ttft --fp "$FP" --w8a8 "$W8A8"
```
