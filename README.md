# nano-vllm-opt

## 项目介绍

项目描述：基于 nano-vLLM 优化 Qwen3-4B 在 RTX 4070 SUPER 12 GB 单卡上的推理性能，围绕低比特量化、KV Cache 压缩与页级驱逐、CUDA 算子融合，提升显存受限场景下的长上下文与并发推理能力。

核心贡献：

1. 量化推理链路：打通 INT8/FP8 W8A8 与 per-token-per-KV-head 8-bit KV Cache；固定 WikiText-2 raw PPL 作为日常量化质量观测门禁，C-Eval/GSM8K 保留为按需 task validation。Serving 指标已切换至新的 open-loop 协议，正式多 seed 结果待重测确认。
2. CUDA 算子融合：为 RMSNorm、SiLU 实现 per-token 动态量化融合算子，避免中间激活写回与回读；并将 KV 反量化融合进 Attention 计算路径，相比先反量化再计算的两阶段路径延迟由 3.11 ms 降至 1.26 ms，同时在 16K 上下文、batch=8 下避免物化约 512 MiB FP16 KV 中间张量。
3. 三级 KV 风险驱逐：以真实 KV pool utilization 和近期 preemption 作为 CRITICAL 门槛；仅在严重压力下按 V/K page-mean score 回收一个独占页，避免把有损 reclaim 当成常规压缩。当前 8K 单波实验未达到默认门槛，尚无可宣称吞吐或长上下文质量收益。

## 环境

```bash
uv sync --extra dev
```

### Qwen3.5-4B text-only bring-up

已支持单卡 text-only：官方 BF16 权重，以及 compressed-tensors 的 INT8 W8A8（RedHatAI）与
FP8 W8A8（Shashwat42）产物；三档权重各自可搭配 BF16 KV 或运行时 FP8 per-token-head KV。
全部使用 eager，vision tower、MTP、prefix cache、KV eviction 与 speculative decoding 暂不接入。
原精度 KV 使用 FlashAttention，且 paged decode 要求 `kvcache_block_size` 是 256 的倍数；
运行时 FP8 KV 使用现有 Triton consumer-fused 路径和 16-token page。

```bash
# FP8 W8A8 权重 + 运行时 FP8 KV（默认，启动终端对话）
uv run python main.py

# 附带初始消息后仍进入交互会话（与 `claude "..."` 一致）
uv run python main.py "解释当前目录的推理链路"

# 单次生成后退出；可将管道内容作为请求上下文（与 `claude -p` 一致）
uv run python main.py -p "解释 FP8 KV 的约束"
cat logs/server.log | uv run python main.py -p "总结下面的错误"

# 默认关闭 Qwen thinking mode，以流式 Markdown 输出优先展示首 token；需要时显式开启
uv run python main.py --thinking

# 官方 BF16 权重 + BF16 KV
uv run python main.py \
  --model "$HOME/huggingface/Qwen3.5-4B" --no-fp8-kv
```

终端对话使用 Rich 的轻量 inline transcript：生成时只刷新当前 assistant 卡片，完成后保留在
终端 scrollback；每轮显示 input/output tokens、TTFT、TPOT、TTLT 和 prompt/decode/E2E 吞吐，`/stats`
查看当前会话的 p50/p95/p99 SLI。输入采用简化的 Claude Code 快捷键：`Enter` 发送、`Ctrl+J` 或
`\\` + `Enter` 换行，可直接粘贴多行代码；生成中按 `Ctrl+C` 强制中止当前请求并继续对话。`/clear`
清空本次上下文，`/exit`（或 `/quit`）退出。`-p` / `--print` 仅输出回复正文后退出，
`--output-format json` 可供脚本消费。

该路径只为 8 层 full-attention 分配 paged KV，并为 24 层 Gated DeltaNet 按 active sequence
维护 conv/recurrent state；序列结束、abort 或 preempt 时回收 state slot。RTX 4070 SUPER 上，
BF16 最后一个 prompt token 的 logits 与 Transformers BF16 baseline 对拍为 `max_abs=0.125`、
`mean_abs=0.02263`，同一 chat prompt 的 16 个 greedy token 完全一致；INT8 W8A8 + BF16 KV
和 INT8 W8A8 + FP8 KV 在该 smoke prompt 上也都产生同一组 16 个 greedy token；六格
（三档权重 × 两档 KV）的 16 个 greedy token 与 SHA256 完全一致。

### Qwen3.5 GDN decode frontend（默认关闭）

`gdn_decode_frontend_backend="cuda"` 把 GDN 的 decode 前半段——按 slot 读取 persistent conv
state、W=4 移位、depthwise 卷积、SiLU、切成连续 grouped Q/K/V——收进**一个** CUDA kernel，
原地更新 conv state，不再经过 pool gather/scatter，也不再对 Q/K 做 `repeat_interleave`。
FLA recurrence、Q/K L2Norm、beta/decay 与既有 FP8 producer fusion 都不变。

默认仍是 `"unfused"`。选 `"cuda"` 需要 Qwen3.5 text-only、TP=1、BF16、
linear key/value heads 与 head dim 及 conv 宽度为 16/32/128/128/4、sm_89；任何一项不满足在
`Config.__post_init__` 或 ModelRunner 直接报错，没有 auto 档，也不按 shape 猜测派发。
prefill、chunked prefill、prefix hit 与混批的 `is_prefill=True` 一律走原路径。

**hybrid decode 的 CUDA graph 只回放精确 bucket**，没有精确 bucket 就 eager（两种 frontend
共用）。GDN 层会对图内**全部** bucket 行 `index_copy_` 写回 conv/recurrent state，用邻近
bucket 回放时 padding 行携带的旧 slot 会被写坏——`tests/quantization/test_gdn_frontend_cudagraph.py`
用真实层 + 真实 state pool 复现了这条路径。非 hybrid 模型的 padded graph 语义不变。

数值上这不是近似替换：frontend 输出、conv state 与整层输出对独立 oracle 与 unfused 路径
**逐位一致**（256 步 rollout、batch/slot 每步重排后仍为 0 误差）；真实 Qwen3.5-4B 的 BF16 与
compressed-tensors W8A8-FP8 贪心解码逐 token 相同，INT8 权重冒烟同样相同。

```bash
uv run pytest tests/kernels/test_gdn_causal_conv_update_qkv.py tests/kernels/test_gdn_frontend_oracle.py -q
uv run pytest tests/basic_correctness/test_gdn_frontend_dispatch.py tests/quantization/test_gdn_frontend_cudagraph.py -q
uv run pytest tests/engine/kv_cache/test_gdn_frontend_state_lifecycle.py -q
uv run pytest tests/benchmarks/test_gdn_frontend.py -q -m "gpu and slow"
```

实测口径与结论边界见 `docs/optimization-report.md` §4.7。

### Qwen3.5 CUDA producer fusion

设置 `quantization="w8a8_fp8"`、`w8a8_fp8_producer_backend="cuda"` 和
`w8a8_producer_fusion=True` 后，两条 producer 直接生成量化 Linear 所需的 FP8 A8 + FP32 scale：

- `operators/gdn/`：per-head RMSNorm → weight → SiLU gate → per-token quant → `out_proj`。
- `operators/fused_quant/cuda/attention_gate_quant.cu`：sigmoid gate → multiply → per-token quant →
  `o_proj`；直接读取 Q/G split 的 strided gate，不额外物化连续 gate 或 FP gated activation。

两者均保留模型的 dtype 舍入位置，scale 覆盖整个 token，而不是每个 head。GDN 的 NaN/Inf
oracle、极小 BF16 scale 倒数溢出和 shared-memory 容量边界有回归测试；算子支持预热后的
CUDA graph capture，但这不等于整模型 graph / PPL / 性能验证。独立 eager baseline 对照的
CUDA Event microbenchmark（100 warmup + 1,000 repeats）在 RTX 4070 SUPER 上测得：decode `M=1`
的 GDN producer 为 **11.53×**（129.9 → 11.3 us），attention gate producer 为 **7.24×**
（82.9 → 11.5 us）；prefill `M=1024` 分别为 **17.64×** 与 **11.17×**。这些数字不含下游
FP8 GEMM，完整口径见 `docs/optimization-report.md` §6.10。INT8 GDN projections 在当前工件中
保留为 BF16，不启用该 FP8 fusion；Qwen3.5 的 MLP producer、Q/K norm + partial RoPE 融合仍未
接入，FLA recurrence 不变。运行状态以 `producer_fusion_capability()` 为准。

```bash
uv run pytest tests/kernels/test_gdn_gated_rmsnorm_quant.py tests/kernels/test_attention_gate_quant.py -q
uv run python -m tests.benchmarks.gdn_producer_fusion --json .pi/work/gdn-producer-fusion.json
```

### Qwen3.5 混合状态抢占恢复

Qwen3.5 的显存回收链路分三级，**不含 active KV eviction**（capability matrix 显式拒绝它）：

1. **Level 1 Prefix Reclaim**——回收 `ref_count == 0` 的 inactive prefix block。Qwen3.5 上
   前缀复用还要额外一份 GDN state 检查点（`hybrid_state_cache_*`），可复用前缀因此被夹在
   「KV 全命中」与「末尾正好是检查点边界」之间；`preemption_recovery="hybrid_swap"` 仍要求
   `enable_prefix_cache=False`。检查点池在 HBM 里，容量有限，回访型 workload 会把它整体
   冲刷掉——`hybrid_state_host_bytes` 因此可选地再加一层 CPU 检查点（见下）；
2. **Level 2 Request Preemption**——显存不足时暂停 running request，默认恢复方式是释放状态
   后重新 prefill（`preemption_recovery="recompute"`）；
3. **Level 3 Hybrid-State Swap**——`preemption_recovery="hybrid_swap"` 时，把该请求的 KV
   payload（及量化 KV 的 scale 页）与 24 层 GDN conv/FP32 recurrent state 作为**同一个
   generation、同一个 token boundary 的 checkpoint** 异步换出到 pinned host memory；恢复时
   重新租用物理页与 state slot，`SWAPPED → RESTORING → RUNNING` 只在 KV 与 GDN 的 H2D
   completion event 都完成后发生。搬运的是 raw stored bytes，不额外量化或近似。

Level 3 是 Level 2 的另一条恢复路径，不是新的 prefix tier，也不是 eviction policy。既有的
Qwen3 实验性 active KV eviction 属于另一条线（见下文「三级 KV 风险驱逐」），不是 Qwen3.5 的
Level 3。

启用该路径必须显式设置正数 `hybrid_swap_host_bytes`。它是 KV 与 GDN 共用的单个 pinned
host 页池总预算，`index_host` 也从中扣除；`hybrid_swap_max_checkpoints` 只限制同时持有的
checkpoint 数，不再按该上限自动预留多份 GDN host state。预算不足以容纳一个满长度
checkpoint 时启动直接失败，不会静默扩大分配。

### GDN 检查点的 CPU 层（可选，默认关闭）

HBM 检查点池的容量竞争来自回访流本身，调大 `hybrid_state_cache_slots` 解决不了；
`hybrid_state_host_bytes` 给出一份**只装 GDN、不装 KV** 的 pinned host 检查点层。查找时在
KV 连续命中范围内取 GPU / CPU 两层中最深的有效边界，同边界优先 GPU；CPU 命中走异步 H2D，
请求在 `PREFIX_RESTORING` 期间持有 KV 引用但不进模型 batch。

| 字段 | 默认 | 说明 |
|---|---|---|
| `hybrid_state_host_bytes` | `0`（关闭） | pinned GDN 张量总预算；份数 = 预算 / 单份大小，装不下一份直接启动失败 |
| `hybrid_state_host_staging_slots` | `1` | 同时在飞的传输份数，**应设为 ≥ `max_num_seqs`**，否则同批请求会互相挤掉写入 |
| `hybrid_state_host_lookup` | `True` | 测量对照开关，False 只 capture 不回填；生产不要动 |
| `hybrid_state_host_sync_restore` | `False` | 测量对照开关，True 阻塞等待 H2D；仅 C 臂使用，生产不要动 |

要求 `enforce_eager=True`、`enable_prefix_cache=True`、`preemption_recovery="recompute"`、
TP=1，与 `hybrid_swap` 互斥（两者是互不借用的两个 pinned 池）。容量必须覆盖工作集的边界数，
否则只是多付一趟 D2H。固定 revisit trace 的 A/B/C/D、请求级 TTFT/TPOT/P95 与 interval/slots/
容量扫描见 [`docs/optimization-report.md`](docs/optimization-report.md) §6.10；它们不是 open-loop
serving 尾延迟结论。复现入口为 `tests/benchmarks/hybrid_prefix_trace.py` 与
`tests/benchmarks/hybrid_prefix_sweep.py`。open-loop revisit A/B/C/D 用统一 serving harness：

```bash
uv run python -m tests.benchmarks.bench_serving \
  --model <Qwen3.5-4B> --prompt-tokens 2304 --output-tokens 8 \
  --traffic-pattern revisit --revisit-docs 6 --revisit-prefix-tokens 2048 \
  --kvcache-dtype fp16 --attention-backend flash_attn --kvcache-block-size 256 \
  --hybrid-state-cache-interval 512 --hybrid-state-cache-slots 2 \
  --stage A:host_bytes=0 \
  --stage B:host_bytes=2147483648,host_staging_slots=2,host_lookup=0 \
  --stage C:host_bytes=2147483648,host_staging_slots=2,host_lookup=1,host_sync_restore=1 \
  --stage D:host_bytes=2147483648,host_staging_slots=2,host_lookup=1,host_sync_restore=0
```

该入口会把 seed 与 measurement 的 host checkpoint 计数、TTFT/request TPOT/E2E/ITL 分位数和
pressure timeline 一起写入 JSON；按 benchmark protocol 跑够多 seed/样本前，结果只作 exploratory
诊断，不改变默认配置。

固定 trace 四档对照（A 无抢占上界 / B recompute / C 同步 swap / D 异步 swap）的复现入口：

```bash
uv run python -m tests.benchmarks.hybrid_swap_bench \
  --contexts 1024,4096,8192 --kv fp16 --weights bf16 --arms A,B,C,D \
  --hybrid-swap-host-bytes 8589934592 \
  --json data/hybrid_swap/context-sweep.json
```

RTX 4070 SUPER、Qwen3.5-4B BF16 + BF16 KV、两条请求的固定 trace 上：decode 中段抢占后恢复到
同一逻辑边界，8K context 下 recompute 需 1484.4 ms，同步 swap 57.1 ms、异步 swap 84.3 ms；
整条 trace 的完成时间 recompute 为无抢占上界的 1.56×，两档 swap 均在 1.04× 以内。四档、三个
context 的 greedy token 输出逐 token 相同；三档权重 × 两档 KV 的六格支持组合同样逐 token
一致。口径、边界与原始数据见[优化报告](docs/optimization-report.md) §7。

## 实测结果

### Serving（待新协议重测）

Serving 已统一为持续泊松到达的 open-loop：engine warmup 后依次执行 traffic warmup、measurement 与 drain。请求级报告 TTFT、request TPOT、E2E/TTLT，流式交付报告真实 token-level ITL；同一测量窗口分列 offered、admitted、completed、request goodput 与 output throughput。timeout 和未完成请求保留在联合 SLO 分母中，逐秒保存 queue、KV 利用率、preemption 与 recomputed prefill token 时间序列。

旧的 closed-loop 并发上限、旧 finite-request goodput 和相关数字已删除，不能与新 JSON 比较或换名复用。正式 headline 仅在每个边界 rate 完成至少 3 seeds、每 seed 至少 100 条且聚合至少 1,000 条 measurement 请求后填写；其名称为“有限测量窗口内最高确认 SLO 通过到达率”，不表示生产长期稳定 QPS。

复现入口：

```bash
uv run python tests/benchmarks/bench_serving.py \
  --model "$MYVLLM_TEST_MODEL_4B" \
  --quantization none --kvcache-dtype fp16 --workload short \
  --rates 1 --seeds 0 \
  --warmup-duration-s 5 --measurement-duration-s 15 --drain-timeout-s 60 \
  --json data/serving/fp16-smoke.json
```

完整协议、结果边界和重测状态见[优化报告](docs/optimization-report.md) §3。

### ARC 前缀缓存替换

目标负载为显存受限、共享长前缀且热点随窗口迁移的离线推理。请求内容来自 QuALITY v1.0.1，
访问顺序使用合成的窗口化热度迁移分布；它不是生产请求 trace。共 3,072 条请求（6 个窗口，
每窗口 512 条），batch=1、输出 1 token，Qwen3-4B W8A8 + INT8 KV、CUDA Graph、无 PagedEviction
与 speculative decoding。实际 KV 池为 4,147–4,148 块，工作集 133,769 块，等效压力
32.25–32.26×。

为控制执行顺序影响，分别运行 LRU→ARC 与 ARC→LRU。下表给出两轮实测值的范围；百分比降幅
均为每轮内部 ARC 相对 LRU 的配对结果，不是跨轮绝对值直接相除。

| 策略 | reuse capture ↑ | prefill tok/req ↓ | mean TTFT ↓ | p50 TTFT ↓ |
|---|---:|---:|---:|---:|
| LRU | 33.84%–33.85% | 4119.5–4119.8 | 313.55–313.63 ms | 307.77–308.49 ms |
| ARC | 37.67%–37.70% | 3920.8–3922.2 | 301.34–302.51 ms | 243.95–246.01 ms |
| ARC vs LRU | **+3.83–3.85 pp** | **−4.79%–−4.82%** | **−3.55%–−3.90%** | **−20.25%–−20.74%** |

两轮均为零抢占、prefill accounting residual 为 0，且同轮策略共享 token fingerprint 与物理
KV 容量。结果支持在该目标负载中默认使用 ARC；它不构成 ARC 对所有访问模式都优于 LRU 的保证。

复现命令：

```bash
uv run python tests/benchmarks/run_paper_experiments.py --workload quality --windows 6 --policies lru,arc --batch-size 1 --output-tokens 1 --tag stable_ab
uv run python tests/benchmarks/run_paper_experiments.py --workload quality --windows 6 --policies arc,lru --batch-size 1 --output-tokens 1 --tag stable_ba
```

### 日常 PPL 质量门禁

固定 WikiText-2 raw test（299,078 tokenizer tokens）的 teacher-forced、cache-aware PPL 是日常
量化质量观测入口。协议使用 `context_length=2048`、`stride=512`、`cache_chunk_size=256`、eager，
不加 BOS/chat template、不生成文本；所有 PPL 以全局 token-weighted NLL 聚合。RTX 4070 SUPER
12 GB 的完整四配置结果如下，`Δmean NLL` 只与表中指定 reference 配对：

| 配置 | mean NLL | PPL | reference | Δmean NLL |
|---|---:|---:|---|---:|
| FP16 权重 + FP16 KV | 2.428460 | 11.341404 | — | — |
| W8A8 权重 + FP16 KV | 2.423051 | 11.280226 | FP16 + FP16 KV | −0.005409 |
| W8A8 权重 + INT8 KV | 2.424764 | 11.299559 | W8A8 + FP16 KV | +0.001712 |
| W8A8 权重 + FP8 KV | 2.425828 | 11.311589 | W8A8 + FP16 KV | +0.002776 |

FP16 重跑的 `Δmean NLL=0.000000`。64K-token regression profile 保留了三种 W8A8 KV 配置的
排序（FP16 KV < INT8 KV < FP8 KV）；16K profile 未保留该排序，不能用于日常回归。当前仅报告
指标，不设阻断阈值。原始 JSON 与 manifest 位于本地 ignored 的 `data/ppl/`。

复现一格：

```bash
uv run python tests/benchmarks/ppl_eval.py \
  --model "$HOME/huggingface/w8a8-community/llmc-a0.8" \
  --quantization w8a8 \
  --kvcache-dtype int8_per_token_head \
  --mode cache_aware \
  --context-length 2048 --stride 512 --cache-chunk-size 256 \
  --reference-json data/ppl/w8a8-fp16-cache-aware-full.json \
  --json data/ppl/w8a8-int8-cache-aware-full.json
```

PPL 评价 next-token distribution，不能换算为 task accuracy，也不是 active eviction 质量证据；
后者仍由 `tests/benchmarks/eviction_retention.py` 的 scheduler-driven retention workload 验证。

### 按需 task validation（历史）

完整 C-Eval（1,346 题）与 GSM8K（1,319 题）的历史 CUDA Graph、seed 0 结果保留用于按需 task
validation，而不再是日常量化门禁：

| 配置 | C-Eval macro acc | GSM8K EM |
|---|---:|---:|
| FP16 权重 + FP16 KV | 73.5% | 87.7% |
| W8A8 权重 + FP16 KV | 72.6% | 88.9% |
| W8A8 权重 + INT8 KV | 73.6% | 89.2% |
| W8A8 权重 + FP8 KV | 72.9% | 88.1% |

逐题配对 McNemar exact test 的差异均不显著（p=0.14–0.65）；单 seed 分数不代表量化带来
能力提升或退化。

### 三级 KV 风险驱逐

本节描述 Qwen3-4B 实验线的三级链路，其 Level 3 是有损的 active KV eviction；Qwen3.5 的
capability matrix 显式拒绝 active eviction，它的 Level 3 是上文的 hybrid-state swap，两条链路
不共享 victim 选择，也不能互相引用结论。

生产路径把有损 reclaim 限制为最后一级：Level 1 是无损的 prefix-cache replacement；Level 2 在
KV allocation failure 时 preempt 并记录重算代价；仅当 KV pool utilization 达到 95%，且最近 32 个
scheduler step 内已有至少 2 次 preemption 时，Level 3 才进入 CRITICAL，按全局最低 V/K page-mean
score 回收一个 closed、非 recent、retention floor 以上且独占的页。利用率降至 90% 后退出
CRITICAL。未达门槛时不会执行有损 reclaim。

本次 8K 主实验（8192+256、Qwen3-4B W8A8 + INT8 KV）没有形成可报告的 Level 3 收益：90% pool
时 KV utilization 约 95.8% 但没有 preemption；87% pool 时达到 100% 但只有 1 次 preemption，均不
满足默认门槛。Baseline/Critical 吞吐分别为 158.16/157.54 tok/s，不能宣称性能收益。

一次 8K request 的 preemption 会释放约 512 页，足以解除该单波 workload 的压力。要验证真实的
Level 3 收益，需要持续到达/open-loop 压力或更长 decode；本轮也没有形成可报告的 long-context
quality-loss 样本。旧的固定预算驱逐、Oldest 对照与“并发 29 / +56%”结果属于已移除实现，不能用于
描述当前生产行为。

完整的实测口径、结论边界与算子归因见 [优化报告](docs/optimization-report.md)。
