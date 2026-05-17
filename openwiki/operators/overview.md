---
type: 算子架构
title: Operators —— 推理 Runtime 的算子子系统
description: 描述 operators/ 的三后端对照体系：attention、quantization、GEMM、W4A16、KV cache store/dequant，以及引擎实际接线和 operator contract。
tags: [operators, triton, attention, gemm, quantization]
---

# Operators

`operators/` 是全部算子的**唯一实现事实源**，承担 attention、producer-fused quantization、通用 per-token 量化、INT8 GEMM、W4A16 与 KV cache store/dequant。`myvllm/` 只负责引擎接线（调度、KV 生命周期、层组装），`myvllm/kernels/` 已整体删除。

## 算子体系概览

```text
operators/
├── mini_flash_attention/     # Attention 算子族
│   ├── pytorch/              # reference / oracle
│   ├── triton/               # 生产路径
│   └── cuda/                 # native CUDA/CuTe（可选）
├── fused_quant/              # 融合量化算子族
│   ├── pytorch/
│   ├── triton/
│   └── cuda/
├── gemm/                     # INT8 GEMM
│   ├── pytorch/
│   ├── triton/
│   ├── cuda/
│   └── cutlass/
├── kv_cache/                 # KV store / dequant
│   ├── pytorch/
│   ├── triton/
│   └── cuda/
└── w4a16/                    # W4A16 GEMM
    ├── pytorch/
    ├── triton/
    └── cuda/
```

每个算子族内部，`pytorch/` 是**独立 oracle**，`triton/` 是当前**生产路径**，`cuda/` 是**原生 CUDA/CuTe 可选后端**。三者平级，调用方必须显式选用；不存在自动 dispatch，也不允许因目标 kernel 不可用而悄悄 fallback 到另一后端。

## Backend 组织

### PyTorch reference

- 职责：提供与生产 Triton kernel **数值等价但实现独立**的 baseline，用于对拍和回归护栏。
- 特点：实现直接、可读，不追求性能；通常用原生 `torch.matmul` / `F.scaled_dot_product_attention` / 逐元素量化模拟。
- 启用方式：算子目录下的 `test.py --backends pytorch,triton`。

### Triton

- 职责：生产 kernel，承担推理 hot path。
- attention 由 `operators.mini_flash_attention.triton` 提供 varlen/paged prefill、paged decode 与 INT8 paged decode。
- 量化由 `operators.fused_quant.triton` 提供 RMSNorm+Quant、SiLU-and-Mul+Quant 与 per-token 量化。
- GEMM 与 W4A16 分别由 `operators.gemm.triton` 和 `operators.w4a16.triton` 提供。
- KV cache 由 `operators.kv_cache.triton` 提供 FP16/INT8 store 与 INT8 dequant。

### CUDA / CUTLASS

- 职责：可选 native 实现，用于验证 CuTe/CUTLASS 路径的上限、或作为 Triton 无法覆盖时的备选。
- 当前 `operators/mini_flash_attention/cuda/`、`operators/kv_cache/cuda/`、`operators/gemm/cuda/`、`operators/gemm/cutlass/`、`operators/w4a16/cuda/` 均为推进中的子任务，默认 CI 与安装不编译；需要时显式执行对应 `build.sh`。
- 缺失 CUTLASS 或 nvcc 环境时**显式报错**，不会静默跳过。

## Attention Operators

算子族路径：`operators/mini_flash_attention/`。引擎实际导入 `operators.mini_flash_attention.triton`。

| 算子 | 关键语义 | 生产路径 |
|---|---|---|
| Varlen Prefill | packed token + `cu_seqlens`，支持 dense FP16/BF16 KV | `varlen_prefill_triton` |
| Paged Prefill | `block_tables` + `cu_seqlens`，消费分页 FP16 KV | `paged_prefill_triton` |
| Paged Decode | decode 阶段按 `block_tables` / `context_lens` 读取 FP16 KV | `paged_decode_triton` |
| INT8 Paged Decode | decode 阶段读取 `uint8` payload + qparams | `paged_decode_int8` |
| INT8 Paged Prefill | prefix/chunked 命中时消费已量化分页 KV | `paged_prefill_int8_triton` |

- `head_dim` 必须是 2 的幂；`kvcache_block_size` 默认 16 且须为不小于 16 的 2 的幂。
- FlashAttention 是**显式可选的对照后端**，仅在 `attention_backend="flash_attn"` 时走 `flash-attn` 库；不是 Triton 的隐式替身。
- CUDA attention backend 是可选能力，需要 CUTLASS 与显式预编译。

## Quantization Operators

### Producer-Fused Quantization

路径：`operators/fused_quant/triton/`。

- `rmsnorm_quantized`：RMSNorm 后接 symmetric INT8 量化，FP32 opmath，round 回模型 dtype 后再量化。
- `silu_and_mul_quantized`：SiLU-and-Mul 后接 symmetric INT8 量化。
- 量化约定：逐 token 对称量化到 `int8`，scale 为 `float32`；全零 scale 固定为 1。

### Per-Token Quantization

- `quant_per_token`：通用逐 token 对称/非对称量化入口，用于 W8A8 激活量化。

### INT8 KV Store

路径：`operators/kv_cache/triton/`。

- `quantize_and_scatter_int8`：在线 per-token-per-KV-head asymmetric `uint8` 量化，并把 qparams `[scale, zero]` 与 payload 写入同一物理 block。
- `store_kvcache`：FP16 KV 分页写入。
- `dequantize_paged_kv`：从分页 `uint8` + qparams 反量化为 FP16/BF16 KV 供 consumer 读取。

INT8 KV 的 `[scale, zero]` 含义、物理生命周期和 consumer 路径在[分页 KV Cache](../architecture/kv-cache.md)统一说明；不要复制为另一套缓存模型。

## GEMM Operators

### INT8 GEMM

路径：`operators/gemm/triton/`。

- `int8_gemm`：W8A8 真实引擎路径的矩阵乘。
- 契约：`a:int8[M,K]`、`b:int8[N,K]`，两侧逐行/逐输出 `float32` scale；int32 accumulate 后一次反量化。
- 拒绝非 int8 输入或 K mismatch。

### W4A16

路径：`operators/w4a16/triton/`。

- `w4a16_gemm`：本项目自研 Triton W4A16 kernel。
- 权重布局：`qweight:int32[K/8,N]`，每 word LSB-first 包 8 个 int4；scale `[K/group_size,N]`；激活为 FP16/BF16。
- Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除，不是本仓库实现。

## Engine Integration

`myvllm.engine.kv_backend` 是 attention + KV 写入的调度层：

- **生产 INT8 KV 路径**：`CudaInt8KVBackend`
  - store：`operators.kv_cache.triton.quantize_and_scatter_int8`
  - prefill（fresh）：`operators.mini_flash_attention.triton.varlen_prefill_triton`（raw FP K/V，不量化）
  - prefill（chunked/prefix）：`operators.mini_flash_attention.triton.paged_prefill_int8_triton`
  - decode：`operators.mini_flash_attention.triton.paged_decode_int8`
- **生产 FP16 KV 路径**：`Fp16KVBackend(attention_backend="triton")`
  - store：`operators.kv_cache.triton.store_kvcache`
  - prefill/decode：`paged_prefill_triton` / `varlen_prefill_triton` / `paged_decode_triton`
- **Oracle 路径**：`TorchReferenceKVBackend`
  - 使用 `operators.kv_cache.pytorch` 与 `operators.mini_flash_attention.pytorch` 实现 INT8 路径的数值对拍，不进入生产调度。
- **Fusion 接入**：`myvllm.layers.layernorm`、`myvllm.layers.activation`、`myvllm.layers.quant` 直接导入 `operators.fused_quant.triton` 的 `rmsnorm_quantized`、`silu_and_mul_quantized`、`quant_per_token`。
- **Linear 接入**：`myvllm.layers.linear` 导入 `operators.gemm.triton.int8_gemm` 与 `operators.w4a16.triton.w4a16_gemm`。

## Operator Contracts

### dtype

- Attention：query/key/value 为 FP16/BF16；INT8 KV payload 必须为 `torch.uint8`。
- Fused quant：输入 FP16/BF16，输出 `int8` + `float32` scale。
- INT8 GEMM：`a`、`b` 必须为 `torch.int8`。
- W4A16：`qweight` 为 `torch.int32`；scale 为 FP16/BF16。

### shape / layout

- Attention：query `[T,Hq,D]`；paged KV `[B,S,Hkv,D]`；`block_tables` `[B, max_blocks]`；`cu_seqlens` 长度 `B+1`。
- INT8 KV：payload `[B,S,Hkv,D] uint8`；qparams `[B,S,Hkv,2]` 同模型 dtype。
- INT8 GEMM：`a[M,K]`、`b[N,K]`、scale shape 与量化约定匹配。
- W4A16：`qweight[K/8,N]`、`scale[K/group_size,N]`。

### failure semantics

- 目标 backend 不可用时必须显式报错：缺失 CUTLASS、dtype 不符、shape mismatch、连续/layout 错误、`slot_mapping` 越界。
- 不自动切换后端；不静默 fallback。

## Correctness & Benchmark

```bash
# attention 三 backend 对拍
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton

# fused quant 对拍与边界
uv run python operators/fused_quant/test.py --backends pytorch,triton
uv run python operators/fused_quant/quant_test.py

# INT8 GEMM / W4A16
uv run python operators/gemm/test.py
uv run python operators/w4a16/test.py

# KV store/dequant
uv run python operators/kv_cache/test.py
```

引擎级验证（证明确实走到了生产路径）：

```bash
uv run pytest tests/kernels/test_int8_gemm.py tests/kernels/test_store_kvcache_int8.py tests/kernels/test_fused_activation_quant.py -q
uv run pytest tests/kernels/test_paged_prefill_int8.py tests/kernels/test_paged_decode_int8.py tests/quantization/test_w4a16_linear.py -q
```

`operators/*/` 的对拍脚本证明**算子本身正确**；`tests/kernels/` 证明**引擎接线正确**。两者职责不重叠。
