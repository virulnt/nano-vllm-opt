# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5 文本推理引擎。以下结果测自单张 RTX 5090 32 GB，模型为 Qwen3.5-9B。

## 实现与性能

### FP8 GEMM 与量化

| 测量项 | 对照 | 结果 |
| --- | --- | ---: |
| Decode FP8 GEMM，21 个形状 | CuTe / cuBLASLt 默认算法 | 几何平均加速 1.19 倍 |
| Prefill FP8 GEMM，21 个形状 | CuTe / cuBLASLt 默认算法 | 几何平均加速 1.08 倍 |
| 9B 主模型权重 | BF16 → W8A8 | 16.68 → 10.23 GiB |
| KV 容量（FP8 KV，MTP 开，并发上限 16） | BF16 主模型 → W8A8 主模型 | 398,112 → 770,544 token |

Tensorwise FP8 GEMM 在 decode 上提速更多，W8A8 节省 6.45 GiB 权重显存。

### GDN 解码与 MTP 验证

| 单层耗时（µs，BF16 递归状态） | 实现 | B=1 | B=4 | B=16 |
| --- | --- | ---: | ---: | ---: |
| 单 token 解码，含 BF16 输出投影 | CUDA | 28.70 | 24.96 | 42.24 |
| 单 token 解码，含 BF16 输出投影 | CuTe | 30.26 | 27.01 | 43.26 |
| 单 token 解码，含 W8A8 输出投影 | CUDA | 15.46 | 20.67 | 32.26 |
| 单 token 解码，含 W8A8 输出投影 | CuTe | 16.01 | 22.72 | 32.26 |
| MTP 验证，4 个候选、5 个位置，计至门控输出 | FlashInfer 分步 | 8.22 | — | — |
| 同上 | CUDA 卷积 + CuTe 递归与归一化 | 7.94 | — | — |
| 同上 | CuTe 融合卷积、递归与归一化 | 7.27 | — | — |

单 token 解码在 B=1、4 时 CUDA 更快，B=1 的 MTP 验证由 CuTe 融合后比 FlashInfer 分步执行少耗时约 12%。

### 混合前缀缓存

| Draft head / GDN verify | GPU 快照槽 | CPU 快照缓存 | TTFT p50 | TTFT p95 |
| --- | ---: | ---: | ---: | ---: |
| BF16 / CuTe | 8 | 关闭 | 8.29 s | 22.44 s |
| BF16 / CuTe | 8 | 32 GiB | 7.34 s | 22.47 s |
| FP8 / CUDA | 8 | 关闭 | 8.64 s | 22.38 s |
| FP8 / CUDA | 8 | 32 GiB | 5.75 s | 20.67 s |

Mooncake 回放计入 517 条请求，开启 CPU 缓存后，两批的首 token 延迟中位数分别缩短 0.95 s 和 2.89 s。

### 抢占恢复

| 恢复方式 | 水位控制 | 58 条受影响请求累计停顿 | 组完成时延 p50 | 重算 token |
| --- | --- | ---: | ---: | ---: |
| 重算 | 关 | 316.9 s | 439.0 s | 185,680 |
| 重算 | 开 | 305.5 s | 433.8 s | 172,514 |
| 换出 KV 与 GDN 状态 | 关 | 184.6 s | 474.5 s | 0 |
| 换出 KV 与 GDN 状态 | 开 | 226.4 s | 427.3 s | 0 |

DAPO 回放 256 条请求，固定 12,288 个 KV 块，开启水位控制时，换出省去全部重算，累计停顿减少 25.9%。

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
uv run python -m benchmark.gdn_verify --out data/verify.json
uv run python -m benchmark.replay --model "$BF16_MODEL" --dtype bf16 --out data/bf16.json
uv run python -m benchmark.replay --model "$FP8_MODEL" --dtype fp8 --out data/fp8.json
uv run python -m benchmark.prefix_cache --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
  --trace data/mooncake/toolagent_trace.jsonl --out data/prefix-run
uv run --with pyarrow python -m benchmark.preemption --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
  --parquet data/dapo/dapo-math-17k.parquet --out data/preemption-run
```

`benchmark.replay` 统计主模型权重。前缀缓存和抢占回放各需一个新目录，默认使用 FP8 draft head。实验参数见[回放配置](benchmark/qwen35-9b.json)。

<details>
<summary>预编译 CUDA 扩展（可选）</summary>


```bash
uv run --with ninja python -c 'from operators.kv import load_extension; load_extension(verbose=True)'
uv run --with ninja python -c 'from operators.quant.cuda import load_extension; load_extension(verbose=True)'
```

如果 NVCC 12.8 与系统默认 GCC 不兼容，可在命令前设置 `CC=gcc-14 CXX=g++-14`。

</details>

[推理实现](docs/qwen35-inference-design.md) · [RTX 5090 测试记录](docs/rtx5090-benchmark-evidence.md)
