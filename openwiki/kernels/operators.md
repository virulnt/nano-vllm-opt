---
type: 算子架构
title: Triton 算子、KV 内核与量化 GEMM
description: 描述 operators 三后端对照体系及引擎实际使用的 Triton 注意力、融合量化、INT8 KV、INT8 GEMM 和 W4A16 内核。
tags: [kernels, triton, attention, gemm]
---

# Triton 算子、KV 内核与量化 GEMM

`operators/` 是 attention 与 producer-fused quantization 的事实源；`myvllm/kernels/` 保留 KV 写入/反量化、INT8 GEMM、W4A16/Marlin。三种 `operators` backend（PyTorch、Triton、CUDA）是平级实现：调用方必须明确选用，绝无自动 dispatch 或失败时换后端。

## 引擎实际接线

`KVCacheBackend` 从 `operators.attention.triton` 导入 varlen prefill、paged prefill、FP decode 和 INT8 paged decode；对照 backend 只调用 PyTorch reference。CUDA attention 是独立可选后端，且明确**不支持 uint8 paged KV**。生产 INT8 KV 的写入由 `myvllm.kernels.store_kvcache_int8.quantize_and_scatter_int8` 完成。

| 内核族 | 关键契约 |
|---|---|
| attention | varlen prefill 用 packed token 与 `cu_seqlens`；paged 路径用 `block_tables`、`context_lens`；Triton `head_dim` 要求 2 的幂 |
| INT8 KV store | K/V `[T,Hkv,D]` FP16/BF16，slot `int32[T]`；payload `[B,S,Hkv,D] uint8`，qparams `[B,S,Hkv,2]` 同 FP dtype |
| INT8 GEMM | `a:int8[M,K]`、`b:int8[N,K]`、两侧逐行/逐输出 scale `float32`；int32 accumulate 后一次反量化 |
| fused quant | RMSNorm 或 SiLU-and-Mul 在 FP32 opmath 后 round 回模型 dtype，再逐 token 对称量化为 `int8` 和 `float32` scale；全零 scale 固定 1 |
| W4A16 | `qweight:int32[K/8,N]`，每 word LSB-first 包 8 个 int4；scale `[K/group_size,N]`，激活为 FP16/BF16 |

INT8 KV 的 `[scale,zero]` 含义、物理生命周期和 consumer 路径在[分页 KV Cache](../architecture/kv-cache.md)统一说明；不要复制为另一套缓存模型。

## 显式失败而不是伪兼容

内核边界会验证 CUDA、dtype、device、连续性和 shape：例如 INT8 KV 拒绝 signed `torch.int8` payload、qparams shape 不符和错误 `slot_mapping`；`int8_gemm` 拒绝非 int8 或 K mismatch；fused quant 拒绝 CPU/FP32/不连续末维；W4A16 拒绝 packed layout 或 group scale 不符。FlashAttention 是显式对照后端，缺库时 `ImportError`，不是 Triton 的隐式替身。

## 测试

```bash
uv run python operators/attention/test.py --backends pytorch,triton
uv run python operators/fused_quant/test.py --backends pytorch,triton
uv run pytest tests/kernels/test_int8_gemm.py tests/kernels/test_store_kvcache_int8.py tests/kernels/test_fused_activation_quant.py -q
uv run pytest tests/kernels/test_paged_prefill_int8.py tests/kernels/test_paged_decode_int8.py tests/kernels/test_marlin_gemm.py -q
```

直接算子脚本覆盖 oracle/Triton 对拍；kernel pytest 进一步覆盖页边界、GQA、FP16/BF16、量化极值和 CUDA graph。CUDA backend 需要 CUTLASS/构建环境，不能把未安装视为自动通过。