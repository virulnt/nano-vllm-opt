# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5-4B 单卡推理优化，目标硬件 RTX 4070 SUPER 12 GB。Qwen3.5 是 Attention 与 Gated DeltaNet（GDN）的混合架构，GDN 层每个请求带一份固定大小的递归状态和卷积状态，前缀缓存和抢占恢复都要把这份状态和 KV 一起处理。

## 功能

- FP8 W8A8 权重（compressed-tensors 格式）与 FP8 KV Cache（每 token、每 KV head 一个 scale）
- GDN 解码 CUDA kernel：直接在状态池上原地更新递归状态，融合门控 RMSNorm；活动递归状态以 INT8 存储（每列一个缩放因子），每步反量化、更新后重新量化
- 激活量化融合：RMSNorm、SiLU 门控直接输出 FP8 激活，线性层前不再单独量化
- 混合前缀缓存：KV 前缀块加对应位置的 GDN 状态快照，快照分 GPU / CPU 两级，递归状态以 INT8 存储
- 抢占换出：KV 与 GDN 状态在同一 token 位置异步换出到 CPU，换回后继续解码，不重新预填充；按解码的块需求提前换出，减少反复抢占

## 性能

环境：RTX 4070 SUPER 12 GB，CUDA 12.8，PyTorch 2.10，Qwen3.5-4B。除特别说明外均为 FP8 W8A8 + FP8 KV。所有数字来自 2026-09-27 的同一批次，配置见 [benchmark/readme-4b.json](benchmark/readme-4b.json)，组间范围和诊断计数见 [docs/benchmark-details.md](docs/benchmark-details.md)。

### 量化

| 权重 / KV | 权重显存 | KV 容量（token） | TPOT（C=8） | WikiText-2 PPL |
| --- | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 7.83 GiB | 41,728 | 23.65 ms | 8.507 |
| FP8 / BF16 | 4.51 GiB | 149,248 | 14.55 ms | 8.548 |
| FP8 / FP8 | 4.51 GiB | 294,032 | 14.28 ms | 8.560 |

BF16 KV 使用 `flash_attn` 与 256 token 的块，FP8 KV 使用 CUDA paged attention 与 16 token 的块。

### GDN 解码

稳态 TPOT，输入 1,024 / 输出 256，C 为并发解码请求数。

| 执行路径 | C=1 | C=8 | C=16 |
| --- | ---: | ---: | ---: |
| FLA 递归（基线） | 13.48 ms | 17.09 ms | 24.30 ms |
| 仅 CUDA 解码 kernel | 12.59 ms | 14.86 ms | 17.06 ms |
| 仅激活量化融合 | 12.69 ms | 16.37 ms | 23.53 ms |
| 两者都开 | 12.07 ms | 14.27 ms | 16.46 ms |

C=16 下降 32.3%，主要来自 CUDA kernel：FLA 路径每步要把状态从池里收集出来、算完再写回，自写 kernel 直接按 slot 读写状态池。

### 混合前缀缓存

回放 [Mooncake Tool&Agent trace](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 前 60 s（313 条请求，前 10 s 预热；到达间隔拉长 6 倍，输入截断到 8K），GPU 快照池 8 槽，CPU 层 2 GiB，3 个 seed。6 槽对照和捕获率见明细。

| 配置 | 每请求实际预填充 token | TTFT p50 | TTFT p95 |
| --- | ---: | ---: | ---: |
| 无前缀缓存 | 5,719 | 4.55 s | 10.32 s |
| 仅 GPU 快照 | 4,013 | 3.30 s | 8.78 s |
| GPU + CPU 快照 | 2,769 | 2.21 s | 7.26 s |

只命中 KV、没有对应 GDN 状态时一个 token 都跳不过，所以「无前缀缓存」也就是「只缓存 KV」。仅 GPU 时有 42.5% 的可复用 token 因快照被淘汰而重算，CPU 层把这部分补了回来。

### 抢占恢复

泊松到达 0.55 req/s，输入 / 输出各 1,024，前缀缓存关闭，KV 限制在 1,024 块（约 8 条满长请求）以制造抢占。0.45 req/s 的中等压力档见明细。时延取 3 个 seed 的中位数，重算 token 为 3 个 seed 合计。

| 恢复方式 | 请求完成时延 p95 | 输出间隔 p99 | 重算 token |
| --- | ---: | ---: | ---: |
| 重算 | 32.92 s | 99.3 ms | 246,565 |
| 换出 | 28.55 s | 30.1 ms | 0 |
| 换出 + 水位 | 28.36 s | 16.2 ms | 0 |

水位指准入时为活动请求预留一块余量，并按解码的块需求提前换出。它把抢占次数从 311 降到 211，输出间隔 p99 在 3 个 seed 间的波动从 16–95 ms 收窄到 16.0–16.5 ms。

## 快速开始

```bash
uv sync --extra dev

# 默认加载 ~/huggingface/Qwen3.5-4B-W8A8-FP8，FP8 KV
uv run python main.py -p "介绍一下 KV Cache"

# BF16 模型 + BF16 KV
uv run python main.py --model ~/huggingface/Qwen3.5-4B --no-fp8-kv
```

## 复现性能数据

需要本地模型和未入库的 `tests/benchmarks/` 测量代码；默认使用 `benchmark/readme-4b.json`。RTX 5090 / 9B 的 `benchmark/readme-9b.json` 是待标定模板，含 `TBD`，不能直接运行；标定后用 `pilot --config <冻结配置>` 指定。

```bash
mkdir -p data/mooncake && curl -L -o data/mooncake/toolagent_trace.jsonl \
  https://raw.githubusercontent.com/kvcache-ai/Mooncake/16b7ba3c7364eb8d36d04378bc7d28013bea1a1e/FAST25-release/traces/toolagent_trace.jsonl

uv run python -m benchmark.experiments pilot --out data/readme-run     # 跑全部实验，中断后加 --resume
uv run python -m benchmark.experiments render --batch data/readme-run  # 从结果生成表格
```

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `operators/recurrent/gdn/` | GDN 解码 kernel、卷积状态更新、快照量化 |
| `operators/gemm/fp8/`、`operators/quant/` | FP8 GEMM 与激活量化 |
| `operators/attention/`、`operators/kv/` | FP8 paged attention 与 KV 写入 |
| `myvllm/engine/kv/` | KV 块管理、前缀缓存 |
| `myvllm/engine/hybrid/` | GDN 状态快照、CPU 层、换出 / 换回 |
| `myvllm/engine/scheduler.py` | 调度、抢占与提前换出 |
| `benchmark/` | 性能实验配置与入口 |

架构图见 [docs/README.md](docs/README.md)。
