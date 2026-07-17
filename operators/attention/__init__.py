"""Attention 算子族：prefill / paged decode 的 PyTorch oracle、Triton 与 CUDA 实现，
`decode_tuning` 为 backend 中立的 split 路由契约，`preprocess` 为写入 KV 前的 Q/K 预处理融合。"""
