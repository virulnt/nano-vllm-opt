# 基于 nano-vLLM 的优化

## 实现了完整的continuous-batching

## 环境同步

项目固定 Python 3.12、PyTorch 2.10、CUDA 12.8 wheel 源和 Transformers 5.10.1。
默认安装社区预编译的 FlashAttention wheel，不需要本机编译 CUDA 扩展：

```bash
cd /home/wangjinxi/Projects/nano-vllm-opt
UV_HTTP_TIMEOUT=600 uv lock
UV_HTTP_TIMEOUT=600 uv sync --extra quant --extra dev
```

如需 Marlin，再同步可选的 Kernel Hub 客户端：

```bash
UV_HTTP_TIMEOUT=600 uv sync --extra quant --extra marlin --extra dev
```

`uv lock` 只解析并更新锁文件；`uv sync` 才按锁文件创建或更新 `.venv`。

## 离线量化与 W4A16 推理

离线量化使用 llm-compressor，并直接保存 compressed-tensors 标准 checkpoint：

```bash
.venv/bin/python scripts/quantize_qwen3_4b_gptq.py
```

脚本使用 wikitext-2 train 的 512 个定长样本，序列长度为 1024。加载产物时无需再执行格式转换：

```python
from myvllm import LLM

llm = LLM(
    "/home/wangjinxi/huggingface/Qwen3-4B-gptq-w4a16",
    quantization="w4a16",
    w4a16_backend="marlin",
)
```

`marlin` 是默认后端；`triton` 是项目内核，便于 AI Infra 开发和调试。Marlin 使用
`RedHatAI/quantization` 固定提交中与 Torch 2.10/CUDA 12.8 匹配的预编译内核，
适合作为性能部署后端。需要研究项目内核时，把 `w4a16_backend` 改为 `"triton"`。

## W8A8 SmoothQuant 精度对比

Qwen3-4B 使用 WikiText-2 test 的 32×512 corpus PPL；各结果均计分 16352 个 token，
数据指纹为 `327c3cb40a65af382a0af38c6ba772c2e48a178786a8889f3e94eb209269ea90`。
权重量化统一使用 llm-compressor GPTQ W8A8，`lm_head` 不量化。

| 配置 | 平滑 | 权重量化 | PPL | Δ vs BF16 |
|---|---|---|---:|---:|
| BF16 | 无 | 无 | 16.1576 | — |
| baseline | LLMC SQ α=0.8 | LLMC GPTQ | 16.2288 | +0.071 |
| naive | 无 | LLMC GPTQ | 16.2973 | +0.140 |
| ours α=0.7（旧） | attn/mlp/down fold | LLMC GPTQ | 16.3704 | +0.213 |
| ours α=0.8（旧） | attn/mlp/down fold | LLMC GPTQ | 16.3909 | +0.233 |
| ours α=0.7（修复后） | 标准 attn/mlp fold | LLMC GPTQ | 16.3562 | +0.199 |
| ours α=0.8（修复后） | 标准 attn/mlp fold | LLMC GPTQ | 16.4102 | +0.253 |
| ours α=0.8（controlled） | 使用 LLMC 实际 scale 的标准 attn/mlp fold | LLMC GPTQ | 16.2742 | +0.117 |

修复后的 fold 每层只包含两组标准映射：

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
