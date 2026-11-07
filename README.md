# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5 文本推理引擎。以下实验面向单张 RTX 5090 32 GB 和 Qwen3.5-9B。

## 实现与性能

### FP8 GEMM 与量化

| 测量项 | 对照 | 结果 |
| --- | --- | ---: |
| Decode tensorwise FP8 GEMM，21 个形状 | CuTe / cuBLASLt 默认算法 | 几何平均加速 1.19 倍 |
| Prefill tensorwise FP8 GEMM，21 个形状 | CuTe / cuBLASLt 默认算法 | 几何平均加速 1.08 倍 |
| 9B 主模型权重 | BF16 → W8A8 | 16.68 → 10.23 GiB |
| KV 容量（FP8 KV、CuTe verify、并发上限 32） | BF16 主模型 → W8A8 主模型 | 280,944 → 653,376 token |

容量测量沿用实验三的无缓存配置，最大序列长度 133,120，显存比例 0.9，每块 16 个 token。[容量测量记录](docs/rtx5090-benchmark-evidence.md#fp8-gemm-与量化)

### GDN MTP 验证

MTP 最多提议 4 个候选。满宽时主模型一次验证 5 个位置，GDN 逐位置保存卷积和递归状态，部分接受时从接受边界继续生成。

| 实现 | 单层中位耗时（B=1，5 个位置） |
| --- | ---: |
| CUDA 卷积 + FlashInfer 递归 + CuTe gated RMSNorm | 8.22 µs |
| CUDA 卷积 + CuTe 递归 + CuTe gated RMSNorm | 7.94 µs |
| CuTe 融合卷积与递归，再做 gated RMSNorm 和卷积检查点写入 | **7.27 µs** |

融合路径用两次 kernel launch，省去卷积结果的中间写回。按未舍入的中位数计算，相对 FlashInfer 分步实现，单层耗时少 0.96 µs（11.7%）。计时从已投影的 QKV、门控输入到归一化输出，包含两类状态检查点，不含投影 GEMM、draft 和 token 接受。数据取三个 seed 各自 CUDA Graph replay 中位数的中位数。[复现脚本](benchmark/gdn_verify.py) · [各 seed 结果](docs/rtx5090-benchmark-evidence.md#gdn-解码与-mtp-验证)

### 混合前缀缓存

单张 RTX 5090，W8A8 主模型、FP8 draft head、CuTe GDN verify。五组各运行一次，回放同一段 120 s Mooncake Tool&Agent trace，到达间隔拉长 5 倍。每组完成 643 条请求。按计划到达时间排除 trace 前 24 s 后，517 条计入 TTFT。

| GPU 前缀快照 | CPU 快照缓存 | 实际 KV 块 | 整轮 prefill token | TTFT p50 | TTFT p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 关闭 | 关闭 | 40,836 | 6,355,499 | 11.33 s | 23.87 s |
| 73 槽 | 关闭 | 34,318 | 4,590,683 | 5.40 s | 20.20 s |
| 73 槽 | 32 GiB | 33,674 | 4,520,075 | 5.38 s | 19.79 s |
| 8 槽 | 关闭 | 40,164 | 5,396,971 | 7.84 s | 21.96 s |
| 8 槽 | 32 GiB | 39,520 | 4,521,611 | 5.85 s | 20.39 s |

本批单次对照中，73 槽仅 GPU 缓存相对无缓存将 TTFT p50 降低 52.4%。增加 32 GiB CPU 缓存后，73 槽 p50 从 5.40 s 降到 5.38 s（0.3%），较早一次对照中则上升。8 槽压力档加入 CPU 缓存后，p50 降低 25.3%，p95 降低 7.2%。[完整结果与历史对照](docs/rtx5090-benchmark-evidence.md#混合前缀缓存)

### 抢占恢复

默认按配置中固定的 4 个 DAPO prompt ID 回放，每题 16 条请求，共 64 条。四种策略固定 10,240 个 KV 块，关闭前缀缓存，使用 FP8 draft head 和 CuTe verify，并开启逐行因果注意力、提案页预留和等待换出释放页。两个 Swap 组均使用 24 GiB host 预算。

| 恢复策略 | 重算 prefill token | 累计生成停顿 | 整批耗时 |
| --- | ---: | ---: | ---: |
| 重算 | 59,812 | 64.76 s | 144.73 s |
| 重算＋水位 | 60,163 | 76.94 s | 146.71 s |
| Swap | 0 | 46.97 s | 145.23 s |
| Swap＋水位 | 0 | 57.39 s | 144.60 s |

11 月 23 日 RTX 5090 单次对照中，开启水位时，Swap 消除重复 prefill，累计生成停顿减少 25.4%。停顿对四组中曾被抢占的同一批 22 条请求求和，只计相邻交付间隔超出 1 s 的部分。整批耗时另列。[测试记录](docs/rtx5090-benchmark-evidence.md#抢占恢复)

## 快速开始

环境为 Linux x86_64、Python 3.12、CUDA 12.8。在仓库根目录运行：

```bash
uv sync --extra dev
export BF16_MODEL="$HOME/huggingface/Qwen3.5-9B"
export FP8_MODEL="$HOME/huggingface/Qwen3.5-9B-W8A8-FP8"

# FP8 W8A8 模型 + FP8 KV
uv run python main.py --model "$FP8_MODEL" --kv-cache-dtype fp8 -p "介绍一下 KV Cache"
# BF16 模型 + 默认 BF16 KV
uv run python main.py --model "$BF16_MODEL"
```

Python API 使用 `from myvllm import LLM, SamplingParams`。KV 默认 BF16，传入 `LLM(..., kvcache_dtype="fp8")` 可启用 FP8 KV。

### 离线量化

安装 `llmcompressor`，将 W8A8 权重导出到新目录或空目录。默认使用 RTN，`lm_head` 保持 BF16。

```bash
bash quant/quantize_fp8.sh --model "$BF16_MODEL" --output "$FP8_MODEL"
# GPTQ
export GPTQ_MODEL="$HOME/huggingface/Qwen3.5-9B-W8A8-GPTQ"
python -m quant.offline --scheme w8a8_fp8 --method gptq --model "$BF16_MODEL" --output "$GPTQ_MODEL"
```

## 性能配置与复现

回放数据使用 [Mooncake Tool&Agent trace](https://github.com/kvcache-ai/Mooncake/blob/16b7ba3c7364eb8d36d04378bc7d28013bea1a1e/FAST25-release/traces/toolagent_trace.jsonl) 和 [DAPO parquet](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674)。`MTP_MODEL` 指向含 `mtp.safetensors` 的目录。

```bash
uv run python -m benchmark.fp8_gemm data/gemm
for seed in 17 18 19; do
  uv run python -m benchmark.gdn_verify --seed "$seed" --out "data/verify-${seed}.json"
done
uv run python -m benchmark.replay --model "$BF16_MODEL" --mtp-model "$MTP_MODEL" --dtype bf16 --out data/bf16.json
uv run python -m benchmark.replay --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" --dtype fp8 --out data/fp8.json
uv run python -m benchmark.prefix_cache --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
  --trace data/mooncake/toolagent_trace.jsonl --out data/prefix-run
uv run --with pyarrow python -m benchmark.preemption --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
  --parquet data/dapo/dapo-math-17k.parquet --out data/preemption-run
```

`benchmark.replay` 的 `--dtype` 指主模型权重格式，两组均使用 FP8 KV。每次输出主模型参数字节数、实际 KV 块数和可容纳的 token 数。前缀缓存和抢占回放各需一个新目录，默认运行全部对照。[实验配置](benchmark/qwen35-9b.json)

<details>
<summary>预编译 CUDA 扩展（可选）</summary>

```bash
uv run --with ninja python -c 'from operators.kv import load_extension; load_extension(verbose=True)'
uv run --with ninja python -c 'from operators.quant.cuda import load_extension; load_extension(verbose=True)'
```

如果 NVCC 12.8 与系统默认 GCC 不兼容，可在命令前设置 `CC=gcc-14 CXX=g++-14`。

</details>

[推理实现](docs/qwen35-inference-design.md) · [RTX 5090 测试记录](docs/rtx5090-benchmark-evidence.md)
