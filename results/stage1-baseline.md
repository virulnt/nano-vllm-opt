# 阶段一结果：四组基线矩阵（W8A8 × INT8 KV，2×2）

> 对应 `docs/project-design-report.md` 阶段一（M1）。四组基线定义收敛于
> `benchmarks/baselines.py`：B0 `fp16`（原精度权重+FP16 KV）、B1 `w8a8_fp16kv`、
> B2 `bf16_int8kv`、B3 `w8a8_int8kv`。
>
> 本文合并了两次独立测试：**§一**（2026-07-25，B0–B3 四组完整）测的是容量与延迟，
> 环境上桌面进程占用约 1.86 GB 显存；**§二**（2026-07-24，B0/B1/B3 三组，未测 B2）
> 测的是吞吐与下游质量，环境更干净。两次环境的绝对值不可跨表直接比较，
> 组内（同一张表）的相对比较不受影响。

## 〇、一句话结论

在一张 12 GB 消费级 RTX 4070 SUPER 上，FP16 Qwen3-4B 只能服务到 4K 上下文（8K 即 OOM）；
W8A8 把权重砍半后同一张卡能吃到 16K 以上，叠加 INT8 KV Cache 把每 token KV 从 144 KB
压到 74.25 KB（KV 池容量相对 FP16 共 **7.6×**），16K 上下文的逐 token 延迟增幅从
+42.7% 压平到 +7.8%；质量在 GSM8K 与 16K passkey 检索上零损失，CUDA graph 下解码吞吐
与 FP16 持平（≈326–330 tok/s）。

## 一、容量与延迟（B0–B3 四组，2026-07-25，桌面占用约 1.86 GB）

**硬件与口径**：RTX 4070 SUPER 12 GB；基座 Qwen3-4B（BF16，36 层，32 q 头/8 kv 头，
head_dim 128）；W8A8 产物 `w8a8-community/llmc-a0.8`（compressed-tensors，
SmoothQuant α=0.8 + GPTQ）；INT8 KV 为在线 per-token-per-KV-head asymmetric uint8；
KV 块 256 token；`gpu_memory_utilization=0.9`，`max_model_len`/`max_num_batched_tokens`
按每格长度精确配额；**全程 eager**（原因见下）。

**为什么全程 eager**：W8A8 的 int8 GEMM 用 `@triton.autotune(key=["M", "N", "K"])`，
每出现一个没见过的 M 会触发约 2 秒的配置扫描；未做 `warmup_shapes` 预热时测到的延迟
可以虚高 17 倍（这不是引擎缺陷的全部——预填充侧 M 连续增长，线上同样会遇到，已修：
`triton_int8_gemm.m_bucket()` 把 M 归到 2 的幂桶，扫描次数从"每个新长度一次"降到
至多 8 次，见 `tests/test_int8_gemm.py`）。乙档（独立反量化，见阶段二）每次读要新分配
临时 KV，与 CUDA graph 的静态显存假设不合，故本轮统一用 eager 比较。

**环境噪声必须记账**：测试期间桌面进程（VS Code / 1Password 等）占用约 1.86 GB，
从 KV 池预算里直接扣。折算成块数：FP16 每块 144 KB 相当于少 49 块，INT8 每块 74.25 KB
相当于少 95 块。**池容量落在两位数区间的格子，跨配置比值不可信**（漂移会主导比值）；
`benchmarks/kv_budget.py` 现在自动做"预算区间相交"检验并告警，本文所有小池格子的
比值均已按此复核，不可信的一格见下方脚注。

### 1.1 KV 池容量（token）

| 配置 | 2K | 4K | 8K | 16K | 32K |
|---|--:|--:|--:|--:|--:|
| B0 fp16 | 5,376 | 4,352 | OOM | OOM | OOM |
| B1 w8a8_fp16kv | 28,416 | 26,624 | 25,088 | 21,504 | OOM |
| B2 bf16_int8kv | 9,216 | 7,680 | OOM | OOM | OOM |
| B3 w8a8_int8kv | **55,296** | **53,504** | **49,408** | **40,960** | OOM |

两条量化各自的贡献：**KV 量化**（B1→B3，池容量三位数区间）1.95×，与每 token 字节比
144/74.25 = 1.94× 理论上界吻合；**权重量化**（B0→B1）5.3×（省下 8.2 GB 权重的一半）。
B0→B2 这一格（池容量两位数区间）比值不可信，已通过区间判据剔除，不作为结论使用。

### 1.2 首字延迟 / 稳态逐 token 延迟（batch=1，ms）

| 配置 | 首字 2K | 首字 4K | 首字 8K | 首字 16K | 稳态 2K | 稳态 4K | 稳态 8K | 稳态 16K | 2K→16K 增幅 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| B0 | 298.0 | 662.4 | OOM | OOM | 27.5 | 33.5 | OOM | OOM | — |
| B1 | 126.8 | 321.3 | 921.3 | 3123.4 | 38.4 | 39.8 | 39.2 | 54.8 | +42.7% |
| B2 | 299.7 | 640.8 | OOM | OOM | 27.5 | 30.8 | OOM | OOM | — |
| B3 | 127.5 | 314.6 | 942.7 | 3027.8 | 42.4 | 42.7 | 42.7 | 45.7 | **+7.8%** |

三条结论：

1. **预填充侧 W8A8 快一倍**：2K 首字延迟只有 B0/B2 的 43%（int8 GEMM 在大 M 计算受限
   区间兑现算力优势）。
2. **解码侧 W8A8 在 eager 下更慢**（38.4 vs 27.5 ms）：每层多出激活量化/int8 GEMM/
   producer fusion 若干次 kernel 启动，小 batch 下被放大；§二证明这部分在 CUDA graph
   下基本消失。
3. **INT8 KV 压平长上下文的解码延迟斜率**：固定 W8A8 权重，KV 换成 INT8 后 2K→16K
   增幅从 +42.7% 降到 +7.8%，16K 这一格 54.8→45.7 ms（**−16.6%**）；短上下文
   （2K~8K）反而略慢，因为此时 KV 流量占比小、反量化算术的开销显不出便宜——收益随
   上下文长度增长，这正是 KV 量化该有的形状。

## 二、吞吐与下游质量（B0/B1/B3 三组，2026-07-24，干净环境，未测 B2）

### 2.1 端到端吞吐（batch=16，512 in / 128 out，含 prefill）

| 配置 | eager tok/s | CUDA graph tok/s | graph 提升 |
|---|--:|--:|--:|
| B0 fp16 | 319.5 | 326.1 | +2% |
| B1 w8a8_fp16kv | 145.5 | 328.2 | +2.26× |
| B3 w8a8_int8kv | 139.7 | 330.4 | +2.37× |

eager 下 W8A8 看似慢 2.2×，主要是每步 kernel 启动开销（W8A8 每层多若干次 launch），
开 CUDA graph 后消除，三配置收敛到 ≈326–330 tok/s **持平**——INT8 KV 与 W8A8 的显存
收益不以吞吐为代价（graph 下）。此工作负载带宽受限，W8A8 的算力收益要在更大
batch/更长上下文（FP16 已 OOM 的区间）才显现。

### 2.2 长上下文质量：needle passkey 检索（samples=5，全深度 1.00）

| 配置 | 2K | 4K | 8K | 16K |
|---|:--:|:--:|:--:|:--:|
| B0 fp16 | 1.00 | 1.00 | **OOM** | **OOM** |
| B1 w8a8_fp16kv | 1.00 | 1.00 | 1.00 | 1.00 |
| B3 w8a8_int8kv | 1.00 | 1.00 | 1.00 | 1.00 |

B0 在 8K 首次 OOM（`allocate_kv_cache` 的 `assert num_kvcache_blocks > 0`），是容量
不足而非无关报错。W8A8 两配置一路跑到 16K（测试上限）无碍——省显存直接换成能跑更长。
**INT8 KV 在 16K、全深度下检索仍 1.00**：per-token K 量化在此探针上零退化，但这是一个
诚实的部分否定——passkey 检索任务本身"结实"，测不出 per-token（含 Key）粒度理论上
对 outlier channel 的压制，更难的长上下文任务（多针检索、LongBench 子集）留作后续。

### 2.3 下游质量：GSM8K（5-shot，limit=200，同种子）

| 配置 | exact_match | Δ vs B0 | Recovery |
|---|--:|--:|--:|
| B0 fp16 | 0.870 | — | — |
| B1 w8a8_fp16kv | 0.865 | -0.005 | 99.4% |
| B3 w8a8_int8kv | 0.870 | 0.000 | **100.0%** |

INT8 KV 叠加在 W8A8 之上没有引入可测的下游退化（恰好回到 B0 水平）——W8A8 与 KV
量化误差叠加在这条推理任务上不失控。W8A8-only 在既有 lm-eval loglikelihood 链路上
覆盖更广（ARC-Challenge 25-shot 90.3%、HellaSwag 10-shot 100.8%，见 README），但那条
链路走整段 fresh prefill、读原精度 KV，**测不到 KV 量化**，故未在此列报 INT8 KV 数。

### 2.4 kernel 融合落点

- 生产端 `myvllm/kernels/store_kvcache_int8.py::quantize_and_scatter_int8`：单 kernel
  完成 per-token-per-KV-head 在线量化 + 分页 scatter 写入。
- 消费端 `myvllm/kernels/paged_decode_int8.py::paged_decode_int8`：decode 注意力回读
  uint8 payload + 反量化 + attention 融合于一次 kernel（三档对照见阶段二）。
- 边界：fresh prefill 仍走 raw FP16（`kv_backend.py` 的 `block_tables is None` 分支），
  只有 decode 与 prefix/chunked prefill 回读 INT8 KV。

## 三、已知局限

1. **needle 探针测不出 per-token K 的理论代价**：质量结论的适用范围要写窄，后续用
   多针检索或 LongBench 子集加压。
2. **样本量**：GSM8K limit=200、needle samples=5 为抽样，非完整社区分数。
3. **§一、§二并非同一次环境**：吞吐/下游质量数字来自更干净的独立测试，容量/延迟数字
   桌面占用约 1.86 GB——组间不可直接拼表，组内相对比较有效。
4. **32K 全列 OOM**：四配置在本环境都到不了 32K，只有块数算术、无实测延迟。
5. **B2 缺吞吐与 GSM8K 列**：`bf16_int8kv` 只测了容量与延迟，端到端吞吐/下游质量留作后续。

## 复现命令

```bash
FP=~/huggingface/Qwen3-4B
W8A8=~/huggingface/w8a8-community/llmc-a0.8

# 容量 / 显存 / 首字与逐 token 延迟（四配置 × 五长度）
.venv/bin/python -m benchmarks.perf_matrix --fp "$FP" --w8a8 "$W8A8"

# 长上下文 needle（三/四配置 × 长度 × 深度 × samples）
.venv/bin/python -m benchmarks.needle_probe --fp "$FP" --w8a8 "$W8A8" --samples 5

# 下游质量：GSM8K
.venv/bin/python scripts/eval_recovery.py --fp "$FP" --w8a8 "$W8A8" --tasks gsm8k --limit 200

# 端到端吞吐（--enforce-eager 0 启用 CUDA graph）
.venv/bin/python -m benchmarks.perf_matrix --fp "$FP" --w8a8 "$W8A8" --enforce-eager 0
```

纯函数与数值单测：

```bash
.venv/bin/python -m pytest tests/test_needle_probe.py tests/test_eval_recovery.py \
    tests/test_subprocess_quant.py tests/test_baselines.py tests/test_kv_budget.py \
    tests/test_int8_gemm.py tests/test_steploop.py -q
```
