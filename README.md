# nano-vllm-opt

面向 Qwen3-4B 的 nano-vLLM 推理实现，包含 compressed-tensors W8A8 INT8/FP8 权重、
scale-only INT8/FP8 分页 KV Cache、Triton/CUDA attention 与连续批处理。

## 性能亮点

在 RTX 4070 SUPER 12 GB 单卡上，针对显存受限和长文本推理延迟问题完成量化推理、
KV Cache 管理与 CUDA 算子优化：

1. **低比特量化与 KV Cache 压缩**：打通 W8A8（INT8）权重量化链路，并实现 INT8/FP8
   per-token-head KV Cache 压缩。单卡 KV 容量提升 6.9×（相对 FP16 基线），满足 SLO
   （TTFT p99 ≤ 500 ms 且 TPOT p99 ≤ 30 ms）的最大并发从 8 提升到 16（2×）；量化
   KV 路径在此基础上额外获得约 2× 容量余量，代价是约 26% 的 decode 吞吐开销
   （见下表）。
2. **量化算子融合与缓存复用**：使用原生 CUDA 融合 RMSNorm、SiLU 与动态量化，并将
   KV 反量化融入注意力计算，减少中间张量读写；8K 上下文下算子加速 2.4×，前缀命中
   首字延迟降低 83%–96%（历史测量，见 `results/`，未在本轮消融中重新验证）。
3. **页级 KV Cache 驱逐**：设计基于 Token 重要性的页级驱逐机制，在 KV 写入阶段同步
   完成评分，避免回扫历史缓存；驱逐决策加速 6.8–84.4×，长输入场景单 Token 延迟
   降低 22%（历史测量，见 `results/`，未在本轮消融中重新验证）。

### Serving 消融（真实 GPU 实测）

Qwen3-4B，`attention_backend=cuda` 原生实现，512 输入 + 256 输出 token，并发
1/4/8/16/32/48，`max_num_batched_tokens=8192`（统一固定，避免并发 16 时因
prefill 分块排队产生的假性能瓶颈），`repeats=3`。其中 `+W8A8_FP8` 为本轮 GEMM
修复后按同口径单独重测，其余四条沿用上一轮测量：

| 阶段 | KV 容量(token) | 满足 SLO 最大并发 | 45 tok/s/user 处吞吐 |
|---|--:|--:|--:|
| FP16 基线 | 9808 | 8 | 386 tok/s |
| +W8A8(INT8 权重) | 34832 | 16 | 1583 tok/s |
| +W8A8_FP8(FP8 权重) | 34816 | 8 | 1443 tok/s |
| +INT8 KV | 67552(1.94×) | 16 | 1172 tok/s |
| +FP8 KV | 67552(1.94×) | 16 | 1180 tok/s |

复现命令：`uv run python -m tests.benchmarks.bench_serving --stage ...`
（完整参数见 `tests/benchmarks/bench_serving.py` 顶部 docstring 的 `--stage` 用例）。

说明：

- **SLO 阈值**借用 MLPerf Inference v5.1 Llama3.1-8B Interactive 档口径
  （TTFT 500 ms / TPOT 30 ms），不是 MLPerf 合规声明——本入口不具备 LoadGen
  驱动、精度门槛与 early-stopping 判定。
- **满足 SLO 最大并发**是闭环定并发下的容量读数，不是 goodput；goodput 需要按
  到达率开环加压，本入口没有请求速率这一维。
- **45 tok/s/user 处吞吐**按相邻并发格线性插值读出系统总吞吐，不是某个并发格的
  裸吞吐——裸吞吐随并发单调上升，不能跨配置比较（把 batch 调大总能把它做高，
  代价是单用户变慢）；固定单用户速率取值才是可比口径。
- **+W8A8_FP8 权重**修复后的 decode（TPOT）与 +W8A8(INT8 权重) 几乎相同（同为
  8-bit 权重、带宽受限），45 tok/s/user 处吞吐由 1307 提升到 1443 tok/s；并发 16
  的 TTFT p99 由 729 ms 降至 528 ms，但仍未跨过 500 ms SLO。剩余差距来自 FP8 GEMM
  在该 prefill shape 上慢于 INT8，而不是 decode——这解释了它"SLO 并发低但 iso
  吞吐不低"的表面矛盾：iso-interactivity 吞吐只由 decode 速度决定，不受 TTFT 影响。
- **INT8 KV / FP8 KV** 的 KV 容量优势（1.94×）在本表的并发上限（48）内尚未转化为
  超过 +W8A8 的 SLO 并发上限——需要更高并发或更长上下文才能验证该优势是否能
  转化为 +W8A8 达不到的并发/上下文能力。

## 完整质量评测（真实 GPU 实测）

结论：在完整 C-Eval 与 GSM8K 上，没有观察到 W8A8、INT8 KV 或 FP8 KV 相对各自
对照组的统计显著质量退化。分数的正负变化应视为当前单 seed 下的抽样/逐题差异，不能
解释为量化带来的能力提升。

为避免把 KV dtype 与 attention 实现混在一起，质量表的四档统一使用
`attention_backend=triton`；上面的 Serving 消融使用 CUDA backend，回答的是另一项性能
问题。运行环境为 RTX 4070 SUPER 12 GB、CUDA Graph、`max_num_seqs=8`、
`max_num_batched_tokens=4096`、seed 0：

| 配置 | C-Eval macro / overall（1346 题） | GSM8K EM（1319 题） | parser 命中 / 截断 | warm-cache 耗时 |
|---|---:|---:|---:|---:|
| FP16 权重 + FP16 KV | 73.5% / 72.9% | 87.7% | 2665/2665 / 0 | 579 s + 503 s |
| W8A8 权重 + FP16 KV | 72.6% / 71.8% | 88.9% | 2665/2665 / 0 | 407 s + 330 s |
| W8A8 权重 + INT8 KV | 73.6% / 72.6% | 89.2% | 2665/2665 / 1 | 791 s + 2117 s |
| W8A8 权重 + FP8 KV | 72.9% / 72.4% | 88.1% | 2665/2665 / 0 | 772 s + 2058 s |

表中耗时依次为 C-Eval + GSM8K wall time。量化 KV 的长 prompt 回读使 GSM8K 明显慢于
FP16 KV；这是当前 Triton 路径的实测代价，不应由质量分数掩盖。INT8 KV 的一次 GSM8K
输出达到 768-token 上限；raw generation 和 `hit_max_tokens` 已保存在结果 JSON 中。

逐题配对的 gain/loss 与 McNemar exact p-value 如下。KV 档以相同 W8A8 权重 + FP16 KV
作为直接对照：

| 变更 | C-Eval gain/loss，p | GSM8K gain/loss，p |
|---|---:|---:|
| FP16 → W8A8 | 65/79，0.279 | 53/38，0.142 |
| W8A8 → INT8 KV | 64/54，0.407 | 42/37，0.653 |
| W8A8 → FP8 KV | 70/62，0.543 | 38/48，0.332 |

这些直接对照均不显著。若把三个量化配置都直接与 FP16 比较，最小的未校正 p-value 是
INT8 KV 的 GSM8K `p=0.035`；它不通过六项比较的 Holm 校正（adjusted `p=0.211`），
因此同样不作为“量化提升”的证据。

### 协议与复现

- C-Eval 使用公开 val 全量 52 学科/1346 题，revision
  `617524a00b307ff6f9933702f724131fe12ca7ce`，以学科等权 macro accuracy 为主指标；
  non-thinking sampling 为 temperature 0.7、top-p 0.8、top-k 20、min-p 0、presence
  penalty 1.5，保留公开的 32768-token 上限。
- GSM8K 使用官方 `main/test` 全量 1319 题，Hugging Face revision
  `740312add88f781978c0658806c59bc2815b9866`，上游 revision
  `openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c`；采用
  non-thinking chat template、few-shot-as-multiturn、greedy generation 与
  flexible-extract exact match。
- W8A8 artifact triple 为
  `Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c` / `llm-compressor-smoothquant-a0.8-gptq-w8a8-ct0.17.1` /
  `triton-w8a8-v1`。manifest 同时记录数据 fingerprint、命令、环境和 dirty files。
- Qwen3 报告的 C-Eval 72.2 没有公开内部 prompt、逐题输出和推理 batch，只能用于近似
  protocol alignment，不能作为逐位一致的验收值。

设置本地模型路径后，分别运行两个 task 可保留每项独立结果和 manifest：

```bash
export FP16_MODEL=/path/to/Qwen3-4B
export W8A8_MODEL=/path/to/llmc-a0.8

common=(--attention-backend triton --max-model-len 40960 \
  --max-num-batched-tokens 4096 --max-num-seqs 8 --enforce-eager 0 --seed 0)

for task in ceval gsm8k; do
  uv run python -m tests.benchmarks.quality_eval --model "$FP16_MODEL" \
    --quantization none --kvcache-dtype fp16 --tasks "$task" "${common[@]}" \
    --json "data/quality-eval-local/${task}-fp16-full.json"
  uv run python -m tests.benchmarks.quality_eval --model "$W8A8_MODEL" \
    --quantization w8a8 --kvcache-dtype fp16 --tasks "$task" "${common[@]}" \
    --json "data/quality-eval-local/${task}-w8a8-full.json"
  uv run python -m tests.benchmarks.quality_eval --model "$W8A8_MODEL" \
    --quantization w8a8 --kvcache-dtype int8_per_token_head --tasks "$task" \
    "${common[@]}" --json "data/quality-eval-local/${task}-w8a8-int8kv-full.json"
  uv run python -m tests.benchmarks.quality_eval --model "$W8A8_MODEL" \
    --quantization w8a8 --kvcache-dtype fp8_per_token_head --tasks "$task" \
    "${common[@]}" --json "data/quality-eval-local/${task}-w8a8-fp8kv-full.json"
done
```

首次运行可能包含 Triton/Inductor compile 与 autotune，不应把 cold-cache timeout 与上表的
warm-cache 正式耗时混用。默认数据入口和协议实现见
`tests/benchmarks/quality_eval.py`。

## 环境

```bash
uv sync --extra dev
```

## 测试

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

GPU kernel 与 CUDA graph 用例由 `gpu` marker 标记；无 CUDA 时会自动跳过。

## 算子正确性对拍

```bash
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton
uv run python operators/fused_quant/test.py
uv run python operators/fused_quant/quant_test.py
uv run python operators/gemm/test.py --backends pytorch,triton
uv run python operators/kv_cache/test.py --backends pytorch,triton
```

这些入口只做 backend 数值对拍；引擎接线、配置和缓存生命周期由 `tests/` 覆盖。