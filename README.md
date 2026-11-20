# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5-9B 单卡推理优化，目标硬件 RTX 5090 32 GB。Qwen3.5 是 Attention 与 Gated DeltaNet（GDN）的混合架构，GDN 层每个请求带一份固定大小的递归状态和卷积状态，前缀缓存和抢占恢复都要把这份状态和 KV 一起处理。

## 功能

- FP8 W8A8 权重（compressed-tensors 格式）与 FP8 KV Cache（每 token、每 KV head 一个 scale）
- GDN 解码 CUDA kernel：直接在状态池上原地更新递归状态，融合门控 RMSNorm；活动递归状态以 FP8（E4M3）存储（每列一个缩放因子），每步反量化、更新后重新量化
- 激活量化融合：RMSNorm、SiLU 门控直接输出 FP8 激活，线性层前不再单独量化
- 混合前缀缓存：KV 前缀块加对应位置的 GDN 状态快照，快照分 GPU / CPU 两级，递归状态默认以 FP8 存储，与活动状态同格式
- 抢占换出：KV 与 GDN 状态在同一 token 位置异步换出到 CPU，换回后继续解码，不重新预填充；按解码的块需求提前换出，减少反复抢占

## 性能

记录环境：RTX 5090 32 GB（sm_120），CUDA 12.8，PyTorch 2.10，Qwen3.5-9B。除特别说明外均为 FP8 W8A8 + FP8 KV。以下为固定批次实测，不代表当前版本的重新测量。

### 量化

| 权重 / KV | 权重显存 | KV 容量（token） | TPOT（C=8） | WikiText-2 PPL |
| --- | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 16.68 GiB | 324,352 | 14.10 ms | 7.123 |
| FP8 / BF16 | 10.23 GiB | 536,832 | 7.75 ms | 7.021 |
| FP8 / FP8 | 10.23 GiB | 1,049,312 | 7.70 ms | 7.026 |

该批次 BF16 KV 与 FP8 KV 的页长分别为 256、16 token，表中结果是整条执行路径的比较，不是单独量化算子的收益。

### GDN 解码

CUDA core 直接按请求 slot 原地更新递归状态，并支持 FP8 状态与融合量化输出。单层递归 core 的 FlashInfer 对照及精度边界见[实测明细](docs/benchmark-details.md#gdn-decode-core-与-flashinfer)，测量入口为 `benchmark.gdn_decode_core_bench`；core 耗时不能代替模型级 TPOT。

### 混合前缀缓存

回放 [Mooncake Tool&Agent trace](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 前 120 s（643 条请求，前 24 s 预热、后 517 条计入；到达间隔拉长 5 倍，输入不截断，最长 120,633 token），最大并发 128，KV 取各配置的自然容量。除「无前缀缓存」一行外，只改 GPU 快照池大小和是否开 CPU 快照层（32 GiB；`Config` 默认 2 GiB）。

| GPU 快照池 | CPU 快照层 | 快照缺失 | 前缀复用捕获率 | 每请求实际预填充 token | TTFT p50 | TTFT p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 无前缀缓存 | — | — | 0% | 10,099 | 5.78 s | 17.65 s |
| 8 槽（0.11 GiB） | 无 | 38.2% | 42.8% | 8,530 | 4.40 s | 15.55 s |
| 8 槽（0.11 GiB） | 32 GiB | 0.0% | 81.0% | 7,133 | 3.42 s | 13.78 s |
| 73 槽（1 GiB，默认） | 无 | 3.3% | 77.7% | 7,253 | 3.46 s | 13.73 s |
| 73 槽（1 GiB，默认） | 32 GiB | 0.0% | 81.0% | 7,133 | 3.40 s | 13.75 s |
| 295 槽（4 GiB） | 无 | 0.0% | 67.5% | 6,456 | 3.28 s | 14.75 s |
| 295 槽（4 GiB） | 32 GiB | 0.0% | 67.6% | 6,455 | 3.33 s | 14.77 s |

4 GiB 两行来自另一组负载：同一 trace 前 300 s（1,788 条，前 60 s 预热、后 1,475 条计入），其余设置相同。窗口更长、请求构成不同，预填充与 TTFT 的绝对值不能和上面五行直接比较，只看同组内开 / 关 CPU 层的差别。

- 快照缺失指「KV 还在、但对应 GDN 快照已被淘汰」的可复用 token 占比。只命中 KV、没有 GDN 状态时一个 token 都跳不过，这部分只能重算。
- 默认配置（73 槽 + CPU 层）相对无前缀缓存：每请求预填充少 29%，TTFT p50 降 41%、p95 降 22%。
- GPU 池只有 8 槽时，38% 的可复用 token 因快照被淘汰而重算；CPU 层把它们全部补回，预填充减少 16%，TTFT p50 降 22%。
- 开 CPU 层后，8 槽与 73 槽的预填充完全相同（7,133）：GPU 快照池大小不再影响复用。4 GiB 时 GPU 池几乎不淘汰快照，CPU 层只命中 3 次、没有收益，多出的 3 GiB 显存只是少留了约 1.2 万块 KV。默认取 73 槽，在 CPU 恢复次数（275 → 19 次）和占用显存之间取中间值。
- 离线回放的完整预算曲线见[明细](docs/benchmark-details.md#混合前缀缓存离线预算曲线)。

### 抢占恢复

负载是分组错开到达的 rollout 回放：取 DAPO-Math-17k 的 16 道题，每题 16 条采样（共 256 条），思考模式，温度 1.0，输出上限 8,192 token。输出长度先用同一模型跑一遍并冻结（241 条到上限、15 条 EOS），各臂回放同一组长度。同组 16 条同时到达，组间按指数分布错开，间隔均值 16.1 s。`max_num_seqs=192`，KV 块数自动分配，前缀缓存关闭。工作点只按「重算 + 水位」臂的压力标定。「被抢占请求」指四臂中任一臂被抢占过的请求（共 61 条）。

| 恢复方式 | 水位 | 被抢占请求停顿总和 | 组完成时延 p50 | 最后完成 | 抢占 / 换出（重复） | 重算 token | 单向搬运 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 重算 | 关 | 1,798 s | 353.5 s | 568.8 s | 103 次抢占（53） | 258,228 | — |
| 重算 | 开 | 1,722 s | 349.8 s | 563.8 s | 100 次抢占（51） | 249,576 | — |
| 换出 | 关 | 1,519 s | 345 s | 563 s | 161 次换出（106） | 0 | 8.19 GiB |
| 换出 | 开 | 1,262 s | 334.6 s | 547.0 s | 114 次换出（64） | 0 | 6.07 GiB |

- 换出把重算降到 0。与「重算 + 水位」相比，「换出 + 水位」的被抢占请求停顿少 27%，完成时刻早约 16 s；未被抢占的请求也早约 9 s。
- 水位让换出更稳定：换出次数 161 → 114，重复换出 106 → 64，「恢复后未前进即再换出」8 → 0，搬运少约 26%。在重算臂上水位的作用很小，停顿只少 4%。

## 快速开始

在仓库根目录执行（`git clone https://github.com/virulnt/nano-vllm-opt.git`）。需要 Linux x86_64、Python 3.12、CUDA 12.8 与 RTX 5090；先自行准备 Qwen3.5-9B BF16 模型及其 **compressed-tensors FP8 W8A8 产物**，模型权重不入库。设置两个路径后：

```bash
uv sync --extra dev
export BF16_MODEL="$HOME/huggingface/Qwen3.5-9B"
export FP8_MODEL="$HOME/huggingface/Qwen3.5-9B-W8A8-FP8"

# FP8 KV 默认开启
uv run python main.py --model "$FP8_MODEL" -p "介绍一下 KV Cache"
# BF16 模型 + BF16 KV
uv run python main.py --model "$BF16_MODEL" --no-fp8-kv
```

运行 9B 时须显式传入 `--model`，不要依赖默认模型路径。

恢复侧的实验参数 `Config.hybrid_swap_restore_headroom_tokens` 默认为 `None`（hybrid swap 且水位开启时预留一整块增长空间）；显式 `0..kvcache_block_size` 只调整换回余量，要求 `preemption_watermark=True`，不改变新请求准入或主动换出。较短视野可能增加重复抢占，默认值未调整。

### 离线量化

Qwen3.5 主线采用 **FP8 W8A8**：权重使用 per-channel RTN，激活使用动态 per-token 量化，不做平滑、无需校准数据。量化方法与接口位于 `myvllm/quant/`，由 `scripts/*.sh` 调用 llm-compressor 导出 compressed-tensors 产物，`lm_head` 保持原精度。

在安装 `llmcompressor` 的量化环境中运行，输出目录须不存在或为空：

```bash
bash scripts/quantize_fp8.sh --model "$BF16_MODEL" --output "$FP8_MODEL"
```

### MTP Draft LM Head（默认 FP8，BF16 可选）

MTP 模式默认用独立的 FP8 W8A8 Draft LM Head：从原始 BF16 Head 按 output channel 量化权重，
每个 Draft Step 的 hidden 按 token 动态量化，复用 CuTe FP8 GEMM，并执行 greedy argmax。
**Target LM Head 不量化**，继续使用 BF16 `F.linear` 做普通 Decode / Target Verification。
MTP Layer 本身也继续使用 BF16。FP8 Head 在 KV/GDN 显存定容之前分配；全词表模式额外常驻约 0.95 GiB 权重。

```bash
# 使用已有的 MTP BF16 产物；默认 fp8。
uv run python main.py --model "$FP8_MODEL" --mtp "$MTP_MODEL" --spec-tokens 2 -p "介绍一下 MTP"
# 复现旧 BF16 Draft Head 行为，比较速度与接受率。
uv run python main.py --model "$FP8_MODEL" --mtp "$MTP_MODEL" --draft-head-dtype bf16 -p "介绍一下 MTP"

# 微基准：Head（含量化/Argmax）耗时，不代表真实 MTP 收益。
uv run python -m benchmark.draft_lm_head_bench --batch-sizes 1 8 16
```

`Config.draft_lm_head_dtype` 允许 `"fp8"`、`"bf16"`，默认 `"fp8"`，只在 MTP 启用时生效；
可与 `mtp_draft_vocab` 的完整/子集词表模式组合。FP8 可能改变 Draft Token 和接受率，
应以端到端 tok/s、ITL、Mean Accepted Length 为准。完整算子覆盖审计见
[Qwen3.5-9B 算子覆盖审计](docs/operator-coverage-9b.md)。

## 性能配置与复现

`benchmark/resume-9b.json` 固定权重容量、8 槽 GPU / 32 GiB CPU 的 Mooncake 前缀缓存，以及 256 条分组 rollout 的四臂对照。先准备模型目录并设置 `BF16_MODEL`、`FP8_MODEL`，再从仓库根目录执行：

```bash
uv run --with pyarrow python -m benchmark.resume prepare \
  --bf16-model "$BF16_MODEL" --fp8-model "$FP8_MODEL" --out data/resume-inputs
uv run python -m benchmark.experiments pilot \
  --config data/resume-inputs/resume-9b-local.json --out data/resume-run
uv run python -m benchmark.gemm_tensorwise_bench data/resume-gemm
uv run python -m benchmark.gdn_decode_core_bench --out data/resume-gdn.json
uv run python -m benchmark.resume render --batch data/resume-run \
  --gemm data/resume-gemm/summary.json --gdn data/resume-gdn.json
```

准备阶段校验固定数据与 token 指纹，不下载模型；测量续跑时给 `pilot` 加 `--resume`，沿用同一配置和输出目录。`render` 仅读取结果，生成 `resume-summary.json` 与 `resume-tables.md`，不重新运行 GPU。完整协议、输入说明与限制见[复现说明](docs/benchmark-details.md#简历指标复现入口)。

新运行测量当前实现，不保证与记录数字完全一致，也不覆盖上述实测表。README 的 295 槽快照结果来自单独的 300 s 窗口，不在这套 8 槽配置内，不能混作同一组对照。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `operators/recurrent/gdn/` | GDN 解码 kernel、卷积状态更新、快照量化 |
| `operators/gemm/fp8/`、`operators/quant/` | FP8 GEMM 与激活量化 |
| `operators/kv/`、`myvllm/engine/kv/flashinfer.py` | FP8 KV 写入；attention 经 FlashInfer 规划与执行 |
| `myvllm/engine/kv/` | KV 块管理、前缀缓存 |
| `myvllm/engine/hybrid/` | GDN 状态快照、CPU 层、换出 / 换回 |
| `myvllm/engine/scheduler.py` | 调度、抢占与提前换出 |
| `benchmark/` | 性能实验配置与入口 |

架构图见 [docs/README.md](docs/README.md)。
