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
