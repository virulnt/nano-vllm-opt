"""Attention 算子族：prefill / paged decode 的 PyTorch oracle、Triton 与 CUDA 实现，
`decode_tuning` 为 backend 中立的 split 路由契约，Q/K 预处理融合位于 `cuda/qk_norm_rope_store.py`。"""
