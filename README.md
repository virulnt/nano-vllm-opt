# nano-vllm-opt

面向 Qwen3-4B 的 nano-vLLM 推理实现，包含 compressed-tensors W8A8 INT8/FP8 权重、
scale-only INT8/FP8 分页 KV Cache、Triton/CUDA attention 与连续批处理。

## 环境

```bash
uv sync --extra dev
```

## 测试

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

GPU kernel 与 CUDA graph 用例由 `gpu` marker 标记；无 CUDA 时会自动跳过。

## 算子正确性对拍

```bash
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton
uv run python operators/fused_quant/test.py
uv run python operators/fused_quant/quant_test.py
uv run python operators/gemm/test.py --backends pytorch,triton
uv run python operators/kv_cache/test.py --backends pytorch,triton
```

这些入口只做 backend 数值对拍；引擎接线、配置和缓存生命周期由 `tests/` 覆盖。