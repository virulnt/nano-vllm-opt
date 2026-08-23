# nano-vllm-opt

## 项目介绍

**nano-vllm-opt：混合模型推理与状态管理优化**（2026.03—至今）

基于 nano-vLLM，面向 RTX 4070 SUPER 12 GB 单卡上的 Qwen3.5-4B 文本推理，围绕低比特量化、
CUDA 算子融合与混合状态管理，降低解码延迟、重复前缀计算和抢占后的重算开销。

- **量化与 CUDA 融合**：INT8/FP8 W8A8 权重 + FP8 KV 推理链路，GDN decode frontend 与
  producer 量化融合合入 CUDA kernel，降低稳态 TPOT。
- **混合前缀复用**：ARC 管理可回收 KV 前缀块，配合 GPU/CPU 两层 GDN 状态检查点池，提升
  联合 SLO 下的通过到达率。
- **混合状态抢占恢复**：KV 与 GDN 状态作为同一 checkpoint 异步换出/恢复，降低抢占后的
  token 停顿。

## 环境

```bash
uv sync --extra dev
```

硬件与版本：RTX 4070 SUPER 12 GB；CUDA 12.8、PyTorch 2.10.0+cu128、Triton 3.6.0。

### Qwen3.5-4B text-only bring-up

支持官方 BF16 权重与 compressed-tensors 的 INT8/FP8 W8A8 产物，可搭配 BF16 KV 或运行时
FP8 per-token-head KV；均为 eager，text-only（vision tower、MTP、prefix cache、KV eviction、
speculative decoding 暂不接入）。

```bash
uv run python main.py                                                     # FP8 W8A8 + 运行时 FP8 KV（默认）
uv run python main.py -p "解释 FP8 KV 的约束"                              # 单次生成后退出
uv run python main.py --model "$HOME/huggingface/Qwen3.5-4B" --no-fp8-kv  # BF16 权重 + BF16 KV
```

### Qwen3.5 GDN decode frontend（默认关闭）

`gdn_decode_frontend_backend="cuda"` 把 GDN decode 前半段合入一个 CUDA kernel，要求
Qwen3.5 text-only、TP=1、BF16、指定 head dim/conv 宽度、sm_89，不满足在 `Config.__post_init__`
直接报错；数值上与 unfused 路径逐位一致。

```bash
uv run pytest tests/kernels/test_gdn_causal_conv_update_qkv.py tests/kernels/test_gdn_frontend_oracle.py -q
uv run pytest tests/basic_correctness/test_gdn_frontend_dispatch.py tests/quantization/test_gdn_frontend_cudagraph.py -q
uv run pytest tests/engine/kv_cache/test_gdn_frontend_state_lifecycle.py -q
```

### Qwen3.5 CUDA producer fusion

`quantization="w8a8_fp8"` + `w8a8_fp8_producer_backend="cuda"` + `w8a8_producer_fusion=True`
把 GDN 归一化门控与 attention 输出门控直接融合进 FP8 per-token 量化产出，跳过中间 BF16 物化。

```bash
uv run pytest tests/kernels/test_gdn_gated_rmsnorm_quant.py tests/kernels/test_attention_gate_quant.py -q
uv run python -m tests.benchmarks.gdn_producer_fusion --json .pi/work/gdn-producer-fusion.json
```

### Qwen3.5 混合状态抢占恢复

`preemption_recovery="hybrid_swap"`（需 `enable_prefix_cache=False`、正数
`hybrid_swap_host_bytes`）把 KV payload 与 24 层 GDN conv/recurrent state 作为同一
checkpoint 异步换出到 pinned host memory，替代默认的 `recompute`（释放状态后重新 prefill）。

```bash
uv run python -m benchmark.hybrid_state_preemption
```

### GDN 检查点的 CPU 层（可选，默认关闭）

`hybrid_state_host_bytes` 给 GDN 状态检查点加一层 pinned host 层（只装 GDN、不装 KV），缓解
HBM 检查点池被回访流冲刷的问题；要求 `enforce_eager=True`、`enable_prefix_cache=True`、
`preemption_recovery="recompute"`、TP=1，与 `hybrid_swap` 互斥。

```bash
uv run python -m tests.benchmarks.hybrid_prefix_sweep
```

## 实测结果

### 公共实验参数

三张主表共用同一硬件与协议基线，同组对照内保持一致；每张表下方只记录与该表相关的偏差。

| 参数 | 内容 |
|---|---|
| 硬件与版本 | RTX 4070 SUPER 12 GB；CUDA 12.8、PyTorch 2.10.0+cu128、Triton 3.6.0；有 manifest 的批次以其记录定位本地工作树，不能统称 `main` 实测；表 1 历史批次缺 manifest |
| 模型与精度 | Qwen3.5-4B；权重与 KV dtype 见各表表头 |
| 执行方式 | eager（`enforce_eager=True`），CUDA graph 未覆盖 |
| 请求配置 | 输入/输出 token 数、并发数或到达率见各表表头 |
| 调度与容量 | `kvcache_block_size`、KV 容量与 host/staging 预算见各表表注 |
| 测量协议 | warmup、重复次数与请求数见各表表注；计时口径见各表脚本 docstring |

三张表分别对应三条简历叙事：

| 简历贡献 | 主指标 |
|---|---|
| 量化与 CUDA 融合 | 稳态 TPOT 降幅 |
| 混合前缀复用 | 联合 SLO 下的通过到达率提升 |
| 混合状态抢占恢复 | 相比重算的抢占后 token 停顿下降 |

仓库根 `benchmark/` 保留固定参数入口，**并非自包含**：四个入口都依赖本地 `tests/` 中的
harness、protocol 或 engine helper。`tests/`、模型及 `data/` 原始结果不随此展示仓库发布，
因此下方命令仅适用于保有这些依赖的本地检出，不能承诺新 clone 后一键复现。
ARC 命中率、kernel 微秒数、PCIe 带宽和 ITL 分布等更细粒度的证据保留在
[优化报告](docs/optimization-report.md) 附录，供面试时解释收益来源。

### 表 1：量化与 CUDA 融合

固定 FP8 W8A8 + FP8 KV、eager、128 输入 / 256 输出，比较 GDN decode frontend 融合与 producer
量化融合的独立收益与组合收益。

| 配置 | 稳态 TPOT，并发 1（ms）↓ | 稳态 TPOT，并发 8（ms）↓ | 输出吞吐，并发 8（tok/s）↑ | 并发 8 TPOT 降幅 |
|---|---:|---:|---:|---:|
| 两种融合均关闭 | 30.599 | 36.494 | 216.38 | 基线 |
| 仅 GDN frontend 融合 | 27.377 | 27.963 | 280.81 | **23.4%** |
| 仅 producer 量化融合 | 28.225 | 34.122 | 231.32 | **6.5%** |
| 两种融合同时开启 | 24.903 | 25.653 | 305.75 | **29.7%** |

5 组成对运行（组间轮换四种消融配置顺序），报告中位数。稳态 TPOT 使用 `decode_interval_mean_s`：
全部序列已出首字、且本步未混入其它序列 prefill 的区间均值；输出吞吐使用总输出 tokens / 整段
trace wall，**分母包含 prefill，与稳态 TPOT 不是同一窗口**。原始样本为本地
`data/quant_cuda_fusion/table1.json`；该历史批次未保存 manifest，不能事后补造其运行身份。
FP8 W8A8 + FP8 KV 与 GDN CUDA frontend + CUDA producer fusion 的这一组合此前未被采集过
（`docs/optimization-report.md` §4.7 明确记为未采集），本表是首次数据。

复现：

```bash
uv run python -m benchmark.quant_cuda_fusion_ablation  # 默认即上表配置
```

**简历主指标：** 最终组合相对基线，并发 8 下稳态 TPOT 降低 **29.7%**（36.494 → 25.653 ms）。

量化的容量与质量另附一个小表（同一份总显存预算，`gpu_memory_utilization` 固定，
`enable_prefix_cache=False` 不涉及 `hybrid_state_cache_slots`；不同 KV 路径的
`kvcache_block_size` 与 attention backend 见环境章节 Qwen3.5-4B bring-up 小节）：

| 配置 | 权重显存（GiB）↓ | 可用 KV 容量（tokens）↑ | cache-aware PPL ↓† |
|---|---:|---:|---:|
| BF16 权重 + 原精度 KV | 7.834 | 61,696 | 8.506520 |
| FP8 W8A8 + 原精度 KV | 4.510 | 168,448（2.73×） | 8.547795（1.0049×） |
| FP8 W8A8 + FP8 KV | 4.510 | 331,760（5.38×） | 8.557832（1.0012×） |

`gpu_memory_utilization=0.97`、`max_num_seqs=1`（BF16 权重在这张 12GB 卡上已经吃掉几乎全部
预算，1 是三档都能跑通的唯一公约值，因此权重显存与 KV 容量在这个并发规模下可比，不代表
生产 `max_num_seqs` 设置）；KV 容量以 token 数归一化，跨 block size（256 vs 16）可比。
† cache-aware PPL 与前两列不同源，由 `tests/benchmarks/ppl_eval.py` 单独实测：WikiText-2 raw
test 全量 297,192 个计分 token、578 个窗口，`context_length=2048`、`stride=512`、
`cache_chunk_size=256`、`seed=0`，完整协议与证据边界见 `docs/optimization-report.md` §8.1。括号
内是相对上一行的 PPL 比值：FP8 权重对 BF16 为 1.004852，FP8 KV 再对 FP8 权重 + 原精度 KV 为
1.001174——但第三行同时换了 attention backend 与 block size（能力矩阵不接受 `triton` + 原精度
KV），那个比值是整套配置的差异而非 FP8 量化本身的误差，第二行对第一行才是干净的权重格式对照。
这一列用 `gpu_memory_utilization=0.80` 且关闭 prefix cache，不是前两列的 0.97——
Qwen3.5 的 GDN 检查点池按 `enable_prefix_cache` 从 cache budget 扣 8 槽约 396 MiB，而 2048 上下文
的一份输出 logits 就要 970 MiB（vocab 248,320），两者在这张 12GB 卡上放不下；PPL 是单序列
teacher forcing，不跨请求复用前缀，关掉检查点池不改变数值。

```bash
uv run python -m benchmark.capacity_profile  # 默认即上表前两列

# PPL 列：三行依次跑，后两行带配对 reference
uv run python tests/benchmarks/ppl_eval.py \
  --model ~/huggingface/Qwen3.5-4B --kvcache-dtype fp16 \
  --attention-backend flash_attn --kvcache-block-size 256 \
  --gpu-memory-utilization 0.80 --disable-prefix-cache \
  --json data/ppl/qwen35-bf16-cache-aware-full.json
uv run python tests/benchmarks/ppl_eval.py \
  --model ~/huggingface/Qwen3.5-4B-W8A8-FP8 --quantization w8a8_fp8 --kvcache-dtype fp16 \
  --attention-backend flash_attn --kvcache-block-size 256 \
  --gpu-memory-utilization 0.80 --disable-prefix-cache \
  --reference-json data/ppl/qwen35-bf16-cache-aware-full.json \
  --json data/ppl/qwen35-w8a8fp8-fp16kv-cache-aware-full.json
uv run python tests/benchmarks/ppl_eval.py \
  --model ~/huggingface/Qwen3.5-4B-W8A8-FP8 --quantization w8a8_fp8 \
  --kvcache-dtype fp8_per_token_head --attention-backend triton --kvcache-block-size 16 \
  --gpu-memory-utilization 0.80 --disable-prefix-cache \
  --reference-json data/ppl/qwen35-w8a8fp8-fp16kv-cache-aware-full.json \
  --json data/ppl/qwen35-w8a8fp8-fp8kv-cache-aware-full.json
```

### 表 2：混合前缀复用

固定共享文档数、共享前缀/输出长度、checkpoint 间隔和资源预算；各行使用相同请求 trace。

| 配置 | 实际 prefill tokens/请求 ↓ | TTFT p50/p99（ms）↓ | request TPOT p50/p99（ms）↓ | 联合 SLO 达成率 ↑ | 最高已确认通过到达率（req/s）↑ |
|---|---:|---:|---:|---:|---:|
| 仅 GPU checkpoint | 2304.0 | 426.6 / 1235.1 | 26.6 / 99.9 | 46.5% [41.3%, 51.8%] | — |
| GPU＋CPU，同步恢复 | 256.0 | 50.7 / 127.6 | 25.6 / 38.0 | 86.0% [81.9%, 89.2%] | — |
| GPU＋CPU，异步恢复 | 256.0 | 50.8 / 136.9 | 25.9 / 36.9 | 85.4% [81.2%, 88.7%] | — |

标称到达率 1 req/s（实测 offered/admitted 0.95 req/s）、`max_num_seqs=6`（GDN active +
checkpoint 槽位共享 cache budget，更大的并发在本卡上会把 GDN state pool 挤爆）、6 篇 ×
2,048-token 共享前缀、2 GiB CPU 检查点层、staging=2、3 seeds × 120 s measurement（measurement
段共 342 条完成请求，另有 27 条 warmup 请求不计入指标）。`实际 prefill tokens/请求` 由
`prefix_cached_blocks_reused` 推得：GPU-only 为 0，两档 CPU 检查点均为 2,952 blocks。该计数器
统计引擎整个生命周期（warmup + measurement 合计 369 条请求），2,952 / 369 = 每请求 8 个
256-token block = 2,048 token 命中，故实际 prefill 为 2,304 − 2,048 = 256 token，与共享前缀
契约精确吻合。

联合 SLO：

```text
#{同时满足 TTFT 和 request TPOT 阈值的请求} / #{测量请求，含失败与超时} ≥ 99%
```

阈值在测试前确定（沿用 `bench_serving.py` 的 short workload 档：TTFT ≤500 ms、request
TPOT ≤30 ms）。**本次窗口 measurement 段聚合 342 条请求，未达到确认协议门槛**（至少 3 seeds、
每 seed ≥120 s 且 ≥100 条、聚合 ≥1,000 条；本轮每 seed 101/131/110 条，per-seed 门槛已过，
差在聚合量）——按门槛需要把 measurement duration 从 120 s 提到约
400 s，本轮未跑；因此上表标记为 exploratory，只能定位边界，不是 confirmation 级 headline。

复现：

```bash
uv run python -m benchmark.hybrid_prefix_reuse  # 默认即上表配置（rate=1、3 seeds、max-num-seqs=6）
```

**简历主指标：** 固定到达率 1 req/s 下，联合 SLO 由仅 GPU checkpoint 的 46.5% 提升到
GPU＋CPU 异步恢复的 85.4%（+38.9 pp）；尚未测出满足 confirmation 门槛且 ≥99% 的通过到达率，
不据此宣称具体 req/s 数字。作为负载条件明确的替代证据，`docs/optimization-report.md` §6.10
的固定回访阶段耗时（同样的 6 篇 × 8 块 revisit、2 GiB CPU 层）从仅 GPU 的 2.482 s 降到
异步恢复的 0.541 s（4.6×）。

### 表 3：混合状态抢占恢复

固定 8K 上下文、输出长度、请求 trace 和 decode 抢占边界；关闭 prefix cache（`enable_prefix_cache=False`
是 `hybrid_swap` 的前置要求），单独测恢复机制。两条请求的固定 trace，`max_num_seqs=2`，
BF16 权重 + BF16 KV，`hybrid_swap_host_bytes=8 GiB`，`max_num_batched_tokens=256`，
`gpu_memory_utilization=0.92`。2026-09-10 重测 **5 组，表内各列取中位数**；每组重建 A/B 与 C/D
两个引擎，各臂先完整 warmup trace 一次，组间轮换 ABCD/DCBA 顺序。

`preemption_recovery` 只有 `recompute` 与 `hybrid_swap` 两个取值，**hybrid_swap 只有异步一条
实现路径**。下表最后一行的「阻塞式对照」不是可选配置，是 benchmark 在抢占后就地自旋到恢复完成
的实验臂，用来给出「这条传输路径在完全不与计算重叠时要多久」的参考。

| 配置 | 状态恢复完成（ms）↓ | 被抢占请求 token 停顿（ms）↓ | 整条 trace 完成时间（s）↓ | 额外重算 tokens ↓ |
|---|---:|---:|---:|---:|
| 无抢占参考 | 不适用 | 不适用 | 4.151 | 0 |
| Recompute | 不适用 | 1655.9 | 5.856 | 8,462 |
| **hybrid_swap（生产实现）** | **126.9** | **179.3** | **4.232** | **0** |
| 阻塞式对照（benchmark 实验臂，非配置） | 30.4 | 84.3 | 4.234 | 0 |

- 前两列是两个口径，不可互换。**状态恢复完成**取自引擎内 `HybridStateCheckpoint` 的 host 时间戳
  （H2D 完成被发现并当场发布状态的时刻），Recompute 没有 checkpoint 因此不适用；**token 停顿**是
  被抢占请求再次产出 token 的时刻，比前者多一次重新入选批次并跑完的 forward（本工作点约 52 ms）。
  更早的版本只在 `llm.step()` 返回后采样，两列必然相等——那是采样点的性质，不是结论。
- 阻塞式对照的 30.4 ms **不是纯传输时间**：它含提交、gather/scatter、pack/unpack 与完成检测，
  不能据此折算纯 DMA 带宽。历史单轮中约 12.6 ms 的提交窗口拆分见报告 §7.8，不与本轮中位数混算。
- **生产实现的 token 停顿高于阻塞式对照，如实保留。** 本轮成对恢复完成差值的中位数在
  batched=256 下为 96.5 ms，4096 下为 51.4 ms；与此前随 forward 时长变化的观测方向一致。
  完成检测仅在 `schedule()` 边界发生是主要候选原因，设备侧排他归因（CUDA event 时间线）尚未做。
- **重复测量仍不足以判定 C/D 的 trace 完成时间优劣。** 256 档成对 D−C wall 差值中位数为
  +19.3 ms，范围 −117.8～+49.5 ms；4096 档为 +19.3 ms，范围 −111.7～+38.1 ms，均有正负翻转。
  表内 C/D 各自中位数之差不等于「每组先相减再取中位数」。这些数据不支持 serving 吞吐结论。
- 被抢占请求 token 停顿的五组范围：重算 1649.8～1660.5 ms，hybrid_swap 178.4～184.2 ms；
  成对 B/D 倍率中位数为 **9.20×**，范围 8.98～9.31×。
- 额外重算 tokens 为整条 trace 两次抢占（`prefill_mid` + `decode_mid`）的合计，与本表其余数字同属
  `max_num_batched_tokens=256`；4096 档为 12,302，不要跨配置引用。checkpoint 每次抢占约 313.5 MiB
  （KV payload + GDN conv/recurrent）。
- 两个工作点共 40 格，greedy 输出与各组无抢占参考逐 token 相同，`idle_poll_steps` 均为 0；
  五组内各臂 KV 池一致，256 档均为 216 blocks，4096 档均为 157 blocks。桌面进程仍占用 GPU，非独占环境。
- 原始样本、逐轮 manifest 与汇总：`data/hybrid_swap/readme-repeats-20260910/`（不入库，本地保留）。
  完整协议、范围与旧单轮结果的区别见报告 §7.8.1。

复现：

```bash
# 同工作点单轮诊断；不是五组汇总
uv run python -m benchmark.hybrid_state_preemption

# 本地主表复测：256/4096 各五组；输出目录必须尚不存在，需完整 tests/ 与模型
TORCH_COMPILE_DISABLE=0 HYBRID_SWAP_REPEAT_DIR=data/hybrid_swap/readme-repeats-new \
  uv run pytest tests/benchmarks/test_hybrid_swap_repeats.py::test_measure_readme_table3_repeats -q -s
```

**简历主指标：** 8K 上下文下 decode 中段抢占，重算到下一 token 的停顿中位数为 1655.9 ms，
hybrid_swap 为 179.3 ms，成对倍率中位数 **9.20×**，且零额外重算 token。该结论只覆盖本节固定
trace；阻塞式对照不是可选配置，也不能把 C/D 的全部恢复差值确定归因于完成检测。暂未做并发调度重构。

完整的实测口径、结论边界与算子归因见 [优化报告](docs/optimization-report.md)。
