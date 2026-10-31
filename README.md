# nano-vllm-opt

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5-9B 单卡推理优化，目标硬件 RTX 5090 32 GB。Qwen3.5 是 Attention 与 Gated DeltaNet（GDN）的混合架构，GDN 层每个请求带一份固定大小的递归状态和卷积状态，前缀缓存和抢占恢复都要把这份状态和 KV 一起处理。

推理引擎仅支持 Qwen3.5 文本模型；离线量化工具支持的架构不等于引擎可加载的架构。

## 功能

- FP8 W8A8 权重（compressed-tensors 格式）与 FP8 KV Cache（每 token、每 KV head 一个 scale）
- GDN 解码 CUDA kernel：直接在状态池上原地更新递归状态，融合门控 RMSNorm；Qwen3.5 的活动递归状态固定以 BF16 存储
- 激活量化融合：RMSNorm、SiLU 门控直接输出 FP8 激活，线性层前不再单独量化
- 混合前缀缓存：KV 前缀块加对应位置的 GDN 状态快照，GPU / CPU 两级递归快照固定为 BF16，保存和恢复不经过 FP8 量化
- 抢占换出：KV 与 GDN 状态在同一 token 位置异步换出到 CPU，换回后继续解码，不重新预填充；按解码的块需求提前换出，减少反复抢占

## 性能

记录环境：RTX 5090 32 GB（sm_120），CUDA 12.8，PyTorch 2.10，Qwen3.5-9B。除特别说明外均为 FP8 W8A8 + FP8 KV。以下为使用 FP8 GDN 活动态、FP8 前缀快照（开启时）的固定批次实测，不代表当前默认 BF16 路径。

### 量化

| 权重 / KV | 权重显存 | KV 容量（token） | TPOT（C=8） | WikiText-2 PPL |
| --- | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 16.68 GiB | 324,352 | 14.10 ms | 7.123 |
| FP8 / BF16 | 10.23 GiB | 536,832 | 7.75 ms | 7.021 |
| FP8 / FP8 | 10.23 GiB | 1,049,312 | 7.70 ms | 7.026 |

该批次 BF16 KV 与 FP8 KV 的页长分别为 256、16 token，表中结果是整条执行路径的比较，不是单独量化算子的收益。

### GDN 解码

CUDA core 直接按请求 slot 原地更新 BF16 / FP32 递归状态，可融合 FP8 输出激活量化；当前 serving 只开放 BF16 状态。单层递归 core 的 FlashInfer 对照及精度边界见[实测明细](docs/benchmark-details.md#gdn-decode-core-与-flashinfer)，测量入口为 `benchmark.gdn_decode_core_bench`；core 耗时不能代替模型级 TPOT。

### 混合前缀缓存

回放 [Mooncake Tool&Agent trace](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 前 120 s（643 条请求，前 24 s 预热、后 517 条计入；到达间隔拉长 5 倍，输入不截断，最长 120,633 token），最大并发 128，KV 取各配置的自然容量。除「无前缀缓存」一行外，只改 GPU 快照池大小和是否开 CPU 快照层（32 GiB；`Config` 默认 2 GiB）。

| GPU 快照池 | CPU 快照层 | 快照缺失 | 前缀复用捕获率 | 每请求实际预填充 token | TTFT p50 | TTFT p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 无前缀缓存 | — | — | 0% | 10,099 | 5.78 s | 17.65 s |
| 8 槽（0.11 GiB） | 无 | 38.2% | 42.8% | 8,530 | 4.40 s | 15.55 s |
| 8 槽（0.11 GiB） | 32 GiB | 0.0% | 81.0% | 7,133 | 3.42 s | 13.78 s |
| 73 槽（约 1 GiB，FP8） | 无 | 3.3% | 77.7% | 7,253 | 3.46 s | 13.73 s |
| 73 槽（约 1 GiB，FP8） | 32 GiB | 0.0% | 81.0% | 7,133 | 3.40 s | 13.75 s |
| 295 槽（4 GiB） | 无 | 0.0% | 67.5% | 6,456 | 3.28 s | 14.75 s |
| 295 槽（4 GiB） | 32 GiB | 0.0% | 67.6% | 6,455 | 3.33 s | 14.77 s |

4 GiB 两行来自另一组负载：同一 trace 前 300 s（1,788 条，前 60 s 预热、后 1,475 条计入），其余设置相同。窗口更长、请求构成不同，预填充与 TTFT 的绝对值不能和上面五行直接比较，只看同组内开 / 关 CPU 层的差别。

- 快照缺失指「KV 还在、但对应 GDN 快照已被淘汰」的可复用 token 占比。只命中 KV、没有 GDN 状态时一个 token 都跳不过，这部分只能重算。
- 历史批次的 73 槽 + CPU 层配置相对无前缀缓存：每请求预填充少 29%，TTFT p50 降 41%、p95 降 22%。
- GPU 池只有 8 槽时，38% 的可复用 token 因快照被淘汰而重算；CPU 层把它们全部补回，预填充减少 16%，TTFT p50 降 22%。
- 开 CPU 层后，8 槽与 73 槽的预填充完全相同（7,133）：GPU 快照池大小不再影响复用。4 GiB 时 GPU 池几乎不淘汰快照，CPU 层只命中 3 次、没有收益，多出的 3 GiB 显存只是少留了约 1.2 万块 KV。该批次用 73 槽在 CPU 恢复次数（275 → 19 次）和占用显存之间取中间值。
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

# FP8 W8A8 模型 + FP8 KV
uv run python main.py --model "$FP8_MODEL" --kv-cache-dtype fp8 -p "介绍一下 KV Cache"
# BF16 模型 + 默认 BF16 KV
uv run python main.py --model "$BF16_MODEL"
```

运行 9B 时须显式传入 `--model`，不要依赖默认模型路径。Python API 入口是 `from myvllm import LLM, SamplingParams`。 CLI 与 SDK 默认均为 BF16 KV；显式选择 FP8 时用 `--kv-cache-dtype fp8` 或 `LLM(..., kvcache_dtype="fp8")`。两种格式共用 FlashInfer。`gdn_state_dtype` 当前只接受 `bf16`，GPU / CPU 前缀快照和 swap 按活动态原格式保存。

恢复侧的实验参数 `Config.hybrid_swap_restore_headroom_tokens` 默认为 `None`（hybrid swap 且水位开启时预留一整块增长空间）；显式 `0..kvcache_block_size` 只调整换回余量，要求 `preemption_watermark=True`，不改变新请求准入或主动换出。较短视野可能增加重复抢占，默认值未调整。

### 离线量化

Qwen3.5 的 W8A8 FP8 权重按输出通道量化，激活在推理时按 token 量化，`lm_head` 保持原精度。离线导出方法由 `myvllm/config.py` 的 `DEFAULT_QUANT_METHOD` 指定，默认 RTN。GPTQ 使用同文件的 `DEFAULT_CALIB_SAMPLES`、`DEFAULT_CALIB_SEQLEN` 和 `DEFAULT_CALIB_SEED`。

在安装 `llmcompressor` 的环境中执行，输出目录须不存在或为空。

```bash
bash quant/quantize_fp8.sh --model "$BF16_MODEL" --output "$FP8_MODEL"
# 显式选择 GPTQ，可用 --calib-samples 和 --calib-seqlen 覆盖校准规模
python -m quant.offline --scheme w8a8_fp8 --method gptq --model "$BF16_MODEL" --output "$GPTQ_MODEL"
```

已加载模型可直接调用 `quant.recipes` 中的 `quantize_rtn`、`quantize_gptq` 和 `quantize_awq`。AWQ 导出 W4A16 供外部引擎使用。Qwen3 和 Llama 的 GPTQ 可加 `--smoothing-strength`，手动折叠 RMSNorm 与 Linear 的函数在 `quant.smoothquant`。

推理时在 `Config` 设置 `quantization`、`w8a8_producer_fusion` 和 `kvcache_dtype`。`quantization=None` 自动检测产物，KV 精度可独立选择 `bf16` 或 `fp8`。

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

如需在计时前预编译 KV 写入或激活量化扩展，在仓库根目录执行对应命令：

```bash
uv run --with ninja python -c 'from operators.kv import load_extension; load_extension(verbose=True)'
uv run --with ninja python -c 'from operators.quant.cuda import load_extension; load_extension(verbose=True)'
```

如果 NVCC 12.8 与系统默认 GCC 不兼容，可在命令前设置 `CC=gcc-14 CXX=g++-14`。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `operators/gdn/` | GDN 解码 kernel、卷积状态更新、FlashInfer 状态转换 |
| `operators/gemm/` | CuTe FP8 GEMM、Draft Head 和 BF16 Target Verify；按 GPU 架构拆分 kernel |
| `operators/quant/cuda.py`、`operators/quant/cute_norm.py` | CUDA 激活量化与 CuTe 归一化 |
| `operators/sampling/vocab_sampling.py` | CuTe 词表 Top-K 与拒绝采样 |
| `operators/common/jit.py`、`operators/common/cute_support.py` | CUDA 扩展加载、CuTe 发射与 GEMM / 采样共用的归约 |
| `operators/kv/` | FP8 KV 写入；attention 经 FlashInfer 规划与执行 |
| `myvllm/engine/kv/` | KV 块管理、前缀缓存 |
| `myvllm/engine/hybrid/` | GDN 状态快照、CPU 层、换出 / 换回 |
| `myvllm/engine/scheduler.py` | 调度、抢占与提前换出 |
| `benchmark/` | 公开性能对照、复现配置与入口 |

架构图见 [docs/README.md](docs/README.md)。
