# nano-vllm-opt

[![CI](https://github.com/wangjinxi0814/nano-vllm-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/wangjinxi0814/nano-vllm-opt/actions/workflows/ci.yml)
[![文档 OpenWiki](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-OpenWiki-1A6FB5)](openwiki/quickstart.md)

在 RTX 4070 SUPER 12 GB 上面向 Qwen3-4B 的三项核心优化：

1. W8A8 + INT8 KV 与融合 Triton kernel；
2. INT8 KV 对 nano-vLLM prefix cache 的适配；
3. page 级 KV cache 驱逐。

PD 解耦、OpenAI API、N-gram 投机解码、W4A16 与 mixed-batch 作为补充能力保留，
不计入三项核心优化。

## 文档

代码导航、架构边界与不变式由仓库内的 OpenWiki 承载（`openwiki/`，AI 生成，用
`openwiki --update` 在本地手动更新，最近一次更新对应的 commit 见
`openwiki/.last-update.json`）：

- [导航与任务路由](openwiki/quickstart.md)——想改什么 → 先读哪页 → 跑哪个测试
- [架构与能力边界](openwiki/architecture/overview.md)——组件、主运行链路、能力归属
- [W8A8 工件与执行](openwiki/quantization/w8a8.md) ·
  [分页 KV Cache](openwiki/architecture/kv-cache.md) ·
  [算子](openwiki/operators/overview.md)

wiki 描述的是代码现状；本 README 与 [`results/`](results/) 下的报告是实测证据，
两者对数值结论不一致时以 `results/` 为准。

## 环境同步

项目固定 Python 3.12、PyTorch 2.10、CUDA 12.8 wheel 源和 Transformers 5.10.1。
默认安装社区预编译的 FlashAttention wheel，不需要本机编译 CUDA 扩展：

```bash
cd /home/wangjinxi/Projects/nano-vllm-opt
UV_HTTP_TIMEOUT=600 uv lock
UV_HTTP_TIMEOUT=600 uv sync --extra quant --extra dev
```

`uv lock` 只解析并更新锁文件；`uv sync` 才按锁文件创建或更新 `.venv`。

## 独立算子（operators/）

全部算子（attention、producer-fused quantization、通用 per-token 量化、W8A8 INT8
GEMM、W4A16、KV cache store/dequant）的实现事实源在仓库根目录的 `operators/`，
`myvllm/kernels/` 已整体删除。每个算子按 `pytorch/`（独立 oracle）、`triton/`（生产
路径）、`cuda/`（native CUDA/CuTe，部分 family 另有 `cutlass/`）分 backend。多个
backend 是平级对照实现，不做自动 dispatch：选错 backend 会报错，不会被悄悄换成
另一个。

```bash
uv run python operators/mini_flash_attention/test.py        # 124 项三 backend 对拍
uv run python operators/fused_quant/test.py      # 448 项，含量化边界与 CUDA graph
uv run python operators/fused_quant/quant_test.py      # 独立 per-token 量化三 backend 对拍
uv run python operators/w4a16/test.py            # W4A16 pytorch/triton 对拍
uv run python operators/mini_flash_attention/benchmark.py   # 微基准（先跑 build.sh 预编译）
```

`operators/gemm/`、`operators/w4a16/` 的 CUDA/CUTLASS backend 仍在推进中。
`operators/kv_cache/` 的 CUDA backend（含 `PagedEviction` 依赖的 `score_sum` 统计）
与 `operators/mini_flash_attention/cuda/` 的原生 CUDA 融合量化 decode（INT8，
单核 + split-K + LSE 归并）均已实现，只覆盖 INT8；FP8 与分页 prefill 是记录在案
的能力边界，不是未实现，见
[`.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`](.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md)。

CUDA backend 是**可选**能力：默认安装与 CPU CI 都不编译它，extension 在第一次调用
kernel 时才构建。attention 的 CuTe 核需要 CUTLASS——用 `CUTLASS_DIR` 指向本地 CUTLASS，
或把它 clone 到 `third_party/cutlass`；缺失时显式报错而不是静默跳过：

```bash
export CUTLASS_DIR=/path/to/cutlass
./operators/mini_flash_attention/cuda/build.sh              # 显式预编译，避免把 nvcc 计入基准
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton   # 无 CUTLASS 时
```

设计与迁移边界见
[`.superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md`](.superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md)
（GEMM/quant/W4A16/KV cache 全量迁移，本节其余内容对应此轮）。

## 测试与 CI

```bash
uv run pytest tests -q -m "not gpu"    # CPU 快回归，578 条，约 10s
uv run pytest tests -q                 # 全量 817 条，需要 CUDA
```

`tests/` 验证的是引擎接线；单个算子的三 backend 对拍与微基准在
[`operators/`](#独立算子operators) 下有各自的入口。

`gpu` marker 由 `tests/conftest.py` 的收集钩子兑现：无 CUDA 时自动跳过，因此同一条
`pytest tests -q` 在有卡和无卡机器上都不会失败，只是覆盖面不同。

CI（GitHub Actions，免费 runner 无 GPU）装 CPU 版 torch 后跑三道闸门：`compileall`
静态检查、`-m "not gpu"` 快回归、以及**无 CUDA 全量回归**——最后一道等价于 marker
自检，需要 GPU 却漏标 marker 的新用例会在这里失败。依赖清单由
`scripts/ci_requirements.py` 从 `pyproject.toml` 与 `uv.lock` 推导，不手抄版本号。

CI 绿**不代表**全量回归通过：kernel 数值、CUDA graph、真模型端到端仍只能在本地
4070 SUPER 上验证，覆盖率同理只统计 CPU 可达路径（约 55%）。

## 离线量化与 W4A16 推理

离线量化使用 llm-compressor，并直接保存 compressed-tensors 标准 checkpoint：

```bash
.venv/bin/python scripts/quantize_w4a16_gptq.py
```

脚本使用 wikitext-2 train 的 512 个定长样本，序列长度为 1024。加载产物时无需再执行格式转换：

```python
from myvllm import LLM

llm = LLM(
    "/home/wangjinxi/huggingface/Qwen3-4B-gptq-w4a16",
    quantization="w4a16",
)
```

W4A16 唯一 backend 是项目内 Triton 实现，不再有后端选择开关；此前依赖 HF Kernel Hub
预编译内核的 Marlin 后端已删除（不是本仓库自研实现，也不体现本项目的算子设计）。

## W8A8 SmoothQuant 精度对比

Qwen3-4B 使用 WikiText-2 test 的 32×512 corpus PPL；各结果均计分 16352 个 token，
数据指纹为 `327c3cb40a65af382a0af38c6ba772c2e48a178786a8889f3e94eb209269ea90`。
权重量化统一使用 llm-compressor GPTQ W8A8，`lm_head` 不量化。

| 配置 | 平滑 | 权重量化 | PPL | Δ vs BF16 |
|---|---|---|---:|---:|
| BF16 | 无 | 无 | 16.1576 | — |
| baseline | LLMC SQ α=0.8 | LLMC GPTQ | 16.2288 | +0.071 |
| naive | 无 | LLMC GPTQ | 16.2973 | +0.140 |
| ours α=0.7 | 标准 attn/mlp fold | LLMC GPTQ | 16.3562 | +0.199 |
| ours α=0.8 | 标准 attn/mlp fold | LLMC GPTQ | 16.4102 | +0.253 |
| ours α=0.8（controlled） | 使用 LLMC 实际 scale 的标准 attn/mlp fold | LLMC GPTQ | 16.2742 | +0.117 |

fold 每层只包含两组标准映射：

- `input_layernorm → q_proj/k_proj/v_proj`
- `post_attention_layernorm → gate_proj/up_proj`

36 层共折叠 72 组；GPTQ 仍量化每层全部 7 个 Linear，共 252 个权重矩阵。因此结果差于
naive 不是因为 q/k/v 或 gate/up 漏量化，也不是因为 `down_proj` 未参与权重量化。

### 与 LLMC α=0.8 scale 的直接比较

用 `原始 RMSNorm 权重 / 折叠后 RMSNorm 权重` 从两份 checkpoint 恢复实际生效的逐通道
scale。比较时逐层去除整体常数，因为统一常数会被动态 A8 scale 与 W8 weight scale 抵消。

| 指标 | 结果 |
|---|---:|
| 全局逐通道 log-scale 相关系数 | 0.9768 |
| 通道差异倍数 P50 | 1.032 |
| 通道差异倍数 P90 | 1.093 |
| 通道差异倍数 P99 | 1.255 |
| 通道差异倍数 P99.9 | 1.546 |
| 单通道最大差异 | 2.23× |

主体 scale 高度相关，排除了公式方向相反；但尾部通道存在足以改变 INT8/GPTQ 误差分配的
明显偏差，最差组集中在模型第 30–34 层。当前 ours 的 SmoothQuant 激活统计来自
nano-vLLM 的 WikiText-2 train 512×512，并使用 `max(abs(x))`；LLMC baseline 在自己的
512×1024 oneshot 校准流程中使用 `max(x)-min(x)`。两者 GPTQ 校准都是 512×1024，因而
现有证据首先指向 SmoothQuant 激活统计的样本和 observer 口径不匹配，而不是 fold 范围或
GPTQ 模块覆盖错误。

controlled 实验进一步从 LLMC α=0.8 checkpoint 的 RMSNorm 权重恢复其实际 72 组 scale，
使用这些完全相同的 scale 调用本项目 `fold_rmsnorm_linears`；每个折叠后 RMSNorm 权重必须
与 LLMC checkpoint 逐位一致，随后才运行同一套 512×1024 GPTQ。PPL 从本项目自采统计的
16.4102 降至 16.2742，改善 0.1360，并优于 naive 的 16.2973。由此确认主要退化来自
SmoothQuant 统计不一致。controlled 与 LLMC oneshot 16.2288 仍相差 0.0454，剩余变量是
两阶段 checkpoint 舍入和重新启动 GPTQ 与 LLMC 单次 oneshot pipeline 的交互。

## W8A8 真实引擎路径的下游 Recovery 与数值保真度

上一节的 PPL 与自研 oracle 校验只反映权重反量化后的语言建模损失，覆盖不到真实
INT8×INT8 kernel。这里补一套走**真实引擎路径**（`quantization="w8a8"` → 激活逐 token
量化 → `int8_gemm`，非反量化 oracle）的评测：进程内 lm-evaluation-harness 适配器驱动
nano-vLLM，FP16 基线与 W8A8 各起独立子进程，逐任务算 Recovery% = W8A8 / FP16。

W8A8 产物为 `llmc-a0.8`（LLMC SmoothQuant α=0.8 + GPTQ，即上表 baseline 配置），抽样
`limit=200`，`lm_head` 不量化。

### 下游任务 Recovery%

| 任务 | 指标 | 样本 | FP16 | W8A8 | Δ | Recovery |
|---|---|--:|--:|--:|--:|--:|
| GSM8K (5-shot) | exact_match | 200 | 0.860 | 0.855 | -0.005 | 99.4% |
| ARC-Challenge (25-shot) | acc_norm | 200 | 0.620 | 0.560 | -0.060 | 90.3% |
| HellaSwag (10-shot) | acc_norm | 200 | 0.640 | 0.645 | +0.005 | 100.8% |
| Macro | — | — | — | — | — | 96.8% |

GSM8K 数学推理几乎无损（99.4%），HellaSwag 在抽样误差内持平；ARC-Challenge 最敏感
（90.3%），是当前 W8A8 主要的下游退化点。`limit=200` 为抽样结果，非完整社区 benchmark
分数（各任务约 ±3.5% 置信区间）。

### 数值保真度门禁（FP16 vs 真实 W8A8 逐 logits）

在 WikiText-2 test 的 2040 个预测位置上比对 FP16 与真实 W8A8 的 logits：

| 指标 | 值 |
|---|--:|
| top-1 一致率 | 92.5% |
| KL 中位数 | 0.0098 |
| KL 均值 | 0.0495 |
| finite 比例 | 100% |

top-1 与 KL 中位数说明主体分布高度一致；该门禁定位为 kernel/loader 回归护栏，不作为质量
终判（KL 在近基线区与下游质量并非线性相关）。

评测脚本：`scripts/eval_recovery.py`（Recovery%）、`scripts/eval_fidelity.py`（保真度门禁）、
`scripts/eval_adapter_parity.py`（适配器 vs HF 后端对齐），纯函数逻辑见
`tests/evals/`。

## W8A8 + INT8 KV Cache 统一 benchmark（12 GB 卡）

在一张 12 GB RTX 4070 SUPER 上把 W8A8 与 INT8 KV Cache 叠起来实测：FP16 Qwen3-4B 只能服务
到 4K 上下文（8K 即 OOM）；W8A8 权重砍半后同卡能吃到 16K，叠加 INT8 KV 把 KV 预算再翻一倍
（相对 FP16 共 **7.6×**），质量在 GSM8K 与 16K passkey 检索上零损失、解码吞吐在 CUDA graph
下与 FP16 持平。

| 配置 | KV 池容量(token) | 最大上下文@bs=1 | 端到端吞吐(tok/s,graph) | GSM8K(limit=200) | 16K passkey |
|---|--:|:--:|--:|--:|:--:|
| FP16 | 7,936（1.0×）| 4K（8K OOM）| 326.1 | 0.870 | 无法运行 |
| W8A8（fp16 KV）| 30,976（3.9×）| ≥16K | 328.2 | 0.865（99.4%）| 1.00 |
| W8A8 + INT8 KV | 60,416（**7.6×**）| ≥16K | 330.4 | 0.870（**100.0%**）| **1.00** |

完整显存账、needle 长度×深度扫、eager vs CUDA graph 吞吐口径、kernel 融合说明与已知局限
见 [`results/archive/block256/baseline.md`](results/archive/block256/baseline.md)、
[`results/archive/block256/fused-attention.md`](results/archive/block256/fused-attention.md)——
两份数据均为 `kvcache_block_size=256` 时代，block=16（当前默认）下尚未重跑，见
[`results/README.md`](results/README.md) 的口径缺口说明。
评测脚本：`scripts/eval_recovery.py`（GSM8K 组合列）、`benchmarks/needle_probe.py`（长上下文
passkey）、`benchmarks/perf_matrix.py`（KV 容量/显存/吞吐）。

## W8A8-FP8 权重路径（compressed-tensors `float-quantized`）

除 `int-quantized`（INT8）外，引擎还直载 llm-compressor `FP8_DYNAMIC` 产物。两者是
**两份不同的 checkpoint**，由 `config.json` 的 `quantization_config.format` 判路，传错
`quantization` 直接报错：

```python
llm = LLM("/home/wangjinxi/huggingface/qwen3-4b-fp8", quantization="w8a8_fp8")
```

产物导出用 `scripts/export_fp8_probe.py --src ~/huggingface/Qwen3-4B --dst ~/huggingface/qwen3-4b-fp8`
（`ignore=["lm_head"]`）。FP8 矩阵乘默认 `w8a8_fp8_gemm_backend="auto_probe"`：按
`(N, K, out_dtype)` × M 区间实测 `torch._scaled_mm` 与自研 Triton 融合尾声两个后端，
结果按运行时签名缓存到 `~/.cache/nano-vllm-opt/`。

Qwen3-4B、RTX 4070 SUPER、FP16 KV、`block=16`、eager 下的三条权重血缘对照：

| 配置 | KV 池容量@2K 格 | 长 prompt TTFT@8K | 并发 32 输出吞吐 | GSM8K(limit=200) |
|---|--:|--:|--:|--:|
| BF16 | 13,280 | 1238.8 ms | 314.9 tok/s | 0.860 |
| W8A8-INT8 | 36,688 | **769.5 ms** | 817.3 tok/s | 0.890 |
| W8A8-FP8 | 36,864 | 875.8 ms | **854.4 tok/s** | 0.870 |

**每一列内部同批次可比，列与列之间是不同批次的运行，不可横向拼读。** 结论是：FP8 相对
INT8 不省显存、GSM8K 差别在抽样噪声内（±2.4 pt），性能按形状分裂——长 prompt 预填充更慢
（8K 时 +13.8%），解码与短 prompt serving 更快（并发 32 吞吐 +4.5%，稳态 TPOT 低 4~10%）。
方法、失败格的真实原因、重复性核查与未覆盖项见
[`results/system/w8a8-fp8/report.md`](results/system/w8a8-fp8/report.md)。
