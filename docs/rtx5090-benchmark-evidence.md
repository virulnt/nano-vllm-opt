# Qwen3.5-9B 在 RTX 5090 上的测试记录

[首页实测摘要](../README.md#代表性实测) · [复现命令](#复现) · [默认配置](../benchmark/qwen35-9b.json)

## 环境

| 项目 | 取值 |
| --- | --- |
| GPU | RTX 5090 32 GB，driver 610.57.04，PCIe Gen5 x16 |
| 软件 | Python 3.12、PyTorch 2.13.0+cu129、Triton 3.7.1、FlashInfer 0.7.3、CuTe DSL 4.8.1、transformers 5.10.1 |
| vLLM 基线 | 0.32.0+cu129，以 `--no-deps` 装入同一环境，只调用其算子 |

测试未记录精确代码版本，以下数字不代表当前提交的性能。抢占恢复在相同依赖和权重下单独测量，PCIe 实测带宽为 H2D 56.8 GB/s、D2H 56.6 GB/s。

## FP8 GEMM 与量化

**算子。** CuTe SM120 rowwise FP8 GEMM 的生产分档对比 vLLM 0.32 的 CUTLASS SM120 kernel，两边 profile 记录的 kernel 名均与预期一致。

| 场景 | 全部 21 个形状 | N ≥ 4096 的 15 个形状 | N = 64 / 1024 的 6 个形状 |
| --- | ---: | ---: | ---: |
| Decode（M = 1 / 8 / 16） | 1.30 倍，21/21 更快 | 1.08 倍，15/15 更快 | 2.03 倍 |
| Prefill（M = 128 / 512 / 2048） | 1.46 倍，16/21 更快 | 1.02 倍，10/15 更快，最大回退 5.5% | 3.52 倍 |

整体几何平均主要由小 N 形状拉高；大形状上两者基本持平。

**整模 A/B。** 同一个 Qwen3.5-9B W8A8 引擎只替换 GEMM，每臂独立进程。B=8，输入 512、输出 64 token，关闭 MTP，启用 CUDA Graph，预热 2 批、测 5 批。

| GEMM | TPOT p50 | 逐批输出吞吐 |
| --- | ---: | ---: |
| vLLM 0.32 | 8.29 ms | 747.1–748.4 tok/s |
| CuTe | 7.84 ms | 778.1–780.6 tok/s |

两组输入相同，profile 中只出现各自的目标 GEMM kernel。两种 GEMM 的舍入不同，40 条输出中 23 条逐 token 一致。

**权重与 KV 容量。** 此项在 PyTorch 2.10 下测量，未在 2.13 下重测。条件为 MTP、CuTe verify、FP8 KV，并发上限 32，最大序列长度 133,120，显存比例 0.9，每块 16 个 token。分别初始化 BF16 与 W8A8 主模型，记录实际分配。

| 主模型 | 主模型参数 | 实际 KV 块 | 可分配 KV token |
| --- | ---: | ---: | ---: |
| BF16 | 16.68 GiB | 17,559 | 280,944 |
| W8A8 | 10.23 GiB | 40,836 | 653,376 |

## GDN MTP 验证

**实验 2：官方 CUDA 路径。** 官方 vLLM 0.32.0 CUDA 13 wheel 配 PyTorch 2.13.0+cu130；CUPTI 确认命中 `gdn_decode_post_conv_mtp_kernel`。B=1、5 个验证位置，单层用 32 步 CUDA Graph、21 次采样，两边均为 2460 MHz。

| vLLM CUDA 单层 | CuTe Verify5 单层 | vLLM CUDA TPOT p50 | CuTe TPOT p50 |
| ---: | ---: | ---: | ---: |
| 13.043 µs | 6.277 µs | 3.958 ms/token | 3.572 ms/token |

整模在同一引擎只替换满宽 B1T5 路径，预热两次，测五条固定输入（输入 512、输出 64 token）。实测 TPOT p50 最大降幅为 9.7%。五条输出中三条逐 token 一致，端到端差值包含投机步数变化，不能全部归因于单层加速。

## 混合前缀缓存

W8A8 主模型、FP8 draft head、CuTe GDN verify、BF16 GDN、FP8 KV，并发上限 32。五组各运行一次，回放同一段 120 s Mooncake Tool&Agent trace。输入 token 按 trace 的 hash 链确定性合成，保留共享前缀关系，到达间隔拉长 5 倍。

- 启用缓存的四组使用 `in_kernel` 快照物化。启用 CPU 缓存时有 2 个 staging 槽，快照间隔 512 token。
- 每组完成 643 条请求，按计划到达时间排除 trace 前 24 s 后，517 条计入 TTFT。
- 五组输入相同，均无抢占；KV 块数按剩余显存分配。

| GPU 前缀快照 | CPU 快照缓存 | 实际 KV 块 | 整轮 prefill token | CPU 恢复 | TTFT p50 | TTFT p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 关闭 | 40,944 | 6,355,499 | — | 14.56 s | 27.38 s |
| 73 槽 | 关闭 | 34,426 | 4,596,859 | — | 6.33 s | 21.46 s |
| 73 槽 | 32 GiB | 33,782 | 4,520,075 | 21 | 6.29 s | 20.68 s |
| 8 槽 | 关闭 | 40,272 | 5,404,699 | — | 9.36 s | 23.56 s |
| 8 槽 | 32 GiB | 39,628 | 4,521,611 | 319 | 6.15 s | 20.68 s |

主要结论：
- **GPU 快照**：73 槽相对无缓存，TTFT p50 降低 56.5%。
- **8 槽加 CPU 层**：恢复 58,747 个块，整轮少算 883,088 个 prefill token，TTFT p50 降低 34.3%、p95 降低 12.2%。
- **73 槽加 CPU 层**：只少算 76,784 个 token，TTFT 差异在单次运行的波动范围内，不作为收益。

每组只跑一次，只核对了请求完成情况与输出长度，未核对逐 token 输出。

## 抢占恢复

按配置中固定的 4 个 DAPO prompt ID 回放，每题 16 条，共 64 条。固定 10,240 个 KV 块，`max_num_seqs=32`，MTP k=4，关闭前缀缓存。四组都使用 FP8 draft head / CuTe verify、逐行因果注意力、提案页预留，并开启等待在途换出释放基础页的选项。两个 Swap 组的 host 预算为 24 GiB。

**实验 4：换回保护复测。** 无水位时，刚换回的队尾若没有生成新 token，且相邻请求能独立释放所需页，则优先换出相邻请求。四组均在计时前增加 B=16、32 的真实 prompt 预热。中断指标按四组曾被抢占的 26 条请求统计。

| 策略 | 整批耗时 | 最长中断 p90 | 断流合计 | 重算 prefill token |
| --- | ---: | ---: | ---: | ---: |
| 重算 | 153.97 s | 11.31 s | 142.7 s | 89,399 |
| Swap＋换回保护 | 148.67 s | 4.10 s | 104.4 s | 0 |

Swap 消除了重算 prefill，整批耗时最大降幅为 5.30 s（3.4%）。最长中断 p90 先取每条请求最长的交付间隔，再在请求间取 nearest-rank p90；断流合计只累计超过 1 s 的完整交付间隔，不含 TTFT。

## 复测协议

默认回放使用 FP8 draft head、CuTe verify、4 个候选和 2,048 个 batch token 预算，按固定输入、到达时间和输出长度做贪心回放。每组使用独立进程，输出到新目录。

- 前缀缓存默认跑五组：关闭缓存，以及 73 槽和 8 槽各自的仅 GPU、加 32 GiB CPU 对照。GPU 快照与活动请求分池，每份 BF16 快照 25.5 MiB。
- 抢占恢复默认跑四组。单轮结果对机器速度和抢占时机很敏感，至少跑三轮并轮换组顺序。还要比较第 1 组到达前各组的吞吐，偏差超过约 3% 的运行视为受环境干扰。

## 复现

在仓库根目录运行。`BF16_MODEL` 和 `FP8_MODEL` 分别指向本地 BF16、W8A8 权重目录，`MTP_MODEL` 指向含 `mtp.safetensors` 的目录。数据集为 [Mooncake Tool&Agent trace](https://github.com/kvcache-ai/Mooncake/blob/16b7ba3c7364eb8d36d04378bc7d28013bea1a1e/FAST25-release/traces/toolagent_trace.jsonl) 和 [DAPO parquet](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674)，实验配置在 [benchmark/qwen35-9b.json](../benchmark/qwen35-9b.json)。每个回放都要输出到一个新目录。

```bash
uv run python -m benchmark.gdn_verify --out data/verify.json
uv run python -m benchmark.replay --model "$BF16_MODEL" --mtp-model "$MTP_MODEL" --dtype bf16 --out data/bf16.json
uv run python -m benchmark.replay --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" --dtype fp8 --out data/fp8.json
uv run python -m benchmark.prefix_cache --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
  --trace data/mooncake/toolagent_trace.jsonl --out data/prefix-run
for round in 1 2 3; do   # 默认组序；不同轮输出分开保存
  uv run --with pyarrow python -m benchmark.preemption --model "$FP8_MODEL" --mtp-model "$MTP_MODEL" \
    --parquet data/dapo/dapo-math-17k.parquet --out "data/preemption-run${round}"
done
```

vLLM 对照需要在同一环境里以 `--no-deps` 另装 vLLM 0.32.0（cu129）。它只提供 GEMM 与 GDN 算子，推理引擎仍是本项目：

```bash
uv run --no-sync python -m benchmark.gdn_verify_vllm reference --data data/verify5_ref.pt
uv run --no-sync python -m benchmark.gdn_verify_vllm vllm --data data/verify5_ref.pt --out data/verify-vllm.json
uv run --no-sync python -m benchmark.fp8_rowwise data/rowwise --sweep
for arm in vllm cute; do
  uv run --no-sync python -m benchmark.fp8_rowwise_e2e --arm "$arm" --batch 8 \
    --model "$FP8_MODEL" --out "data/e2e-gemm-${arm}.json"
done
```
