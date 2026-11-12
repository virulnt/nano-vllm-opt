# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5 单卡文本推理引擎。用 CuTe 实现 W8A8 FP8 矩阵乘和 Gated DeltaNet（GDN）多 token 验证；调度器同时管理 Attention KV 与 GDN 状态，让请求能复用共享前缀，也能在显存不足时换出到 CPU 后恢复。

## 代表性实测

Qwen3.5-9B，单张 RTX 5090（32 GB），PyTorch 2.13.0（GDN CUDA 对照用 cu130，其余表中结果用 cu129）。以下是固定实验批次的结果，不代表所有负载。

| 场景 | 对照与结果 |
| --- | --- |
| FP8 解码 | 同一引擎、batch 8，只把 vLLM 0.32 GEMM 换成 CuTe：每个输出 token 的耗时（TPOT p50）从 **8.29 降至 7.84 ms**。 |
| GDN 验证 | batch 1、5 个位置，vLLM 0.32 官方 CUDA 路径单层 **13.04 µs**，CuTe Verify5 为 **6.28 µs**；同引擎 TPOT p50 从 3.958 降至 3.572 ms/token，降低 **9.7%**（第 2 轮）。 |
| 共享前缀 | Mooncake 回放，GPU 只留 8 个快照槽时，加 32 GiB CPU 缓存使首 token 延迟（TTFT p50）从 **9.36 降至 6.15 s**（517 条请求，每组一次）。 |
| 抢占恢复 | 64 条 DAPO 请求，无水位 Swap 加换回保护后，相比重算，最长中断 p90 从 **11.31 降至 4.10 s**，整批耗时从 **153.97 降至 148.67 s**（第 3 轮）。 |

[完整对照与测量条件](docs/rtx5090-benchmark-evidence.md) · [架构图与实现](docs/qwen35-inference-design.md)

## 快速开始

在 Linux x86_64、Python 3.12 环境，从仓库根目录运行。`--model` 指向本地 W8A8 权重目录；`--kv-cache-dtype fp8` 启用 FP8 KV 缓存，默认是 BF16。

```bash
uv sync
uv run python main.py --model "$HOME/huggingface/Qwen3.5-9B-W8A8-FP8" --kv-cache-dtype fp8 -p "介绍一下 KV Cache"
```

<details>
<summary>只有 BF16 权重？先导出 W8A8 模型</summary>

量化环境需安装 `llmcompressor`。选择 RTN 或 GPTQ，输出到新目录或空目录；`lm_head` 保持 BF16。

```bash
export BF16_MODEL="$HOME/huggingface/Qwen3.5-9B"
bash quant/quantize_fp8.sh --model "$BF16_MODEL" --output "$HOME/huggingface/Qwen3.5-9B-W8A8-FP8"  # RTN
python -m quant.offline --scheme w8a8_fp8 --method gptq \
  --model "$BF16_MODEL" --output "$HOME/huggingface/Qwen3.5-9B-W8A8-GPTQ"  # GPTQ
```

</details>

## 复现

[混合前缀缓存边界测试](examples/test_hybrid_prefix.py)（无需 GPU）：`uv run --extra dev pytest -q examples/test_hybrid_prefix.py`。KV 命中 4 块但 GDN 快照只到第 2 块时，检查 prefill 是否计划补算第 3、4 块，不比较模型输出。

在 RTX 5090 上从仓库根目录运行 GDN 单层验证微基准，无需模型权重或数据集。输出路径不能已存在。

```bash
uv run python -m benchmark.gdn_verify --out data/verify.json
```

整模 FP8 解码、Mooncake 前缀缓存和 DAPO 抢占回放见[完整复现命令与数据集](docs/rtx5090-benchmark-evidence.md#复现)。
