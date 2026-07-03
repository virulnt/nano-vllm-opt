"""Attention、量化、GEMM 与 KV cache 算子的实现及多 backend 对照入口；`myvllm/` 仅负责引擎接线。

W4A16 的生产 Triton 实现在 `myvllm/layers/w4a16_triton.py`，不属于本包的多 backend 算子族。
"""
