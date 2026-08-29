"""写入 KV 前的 attention 预处理融合（Q/K RMSNorm + RoPE + 量化 KV store）。目前只有 Qwen3-4B decode 的 CUDA 实现。"""
