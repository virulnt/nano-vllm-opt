---
type: 算子架构
title: 算子抽象、后端注册与生产接线
description: 说明 operators/ 的算子族注册表、PyTorch/Triton/CUDA/CUTLASS/CuTe 平级后端、角色标签，以及注意力、量化、INT8/FP8 GEMM 与 KV Cache 的张量和失败契约。
tags: [operators, triton, cuda, attention, gemm, quantization]
openwiki:
  roles: [architecture, integration]
  change_kinds: [operator-contract, backend, registry, kv-contract]
  source_paths: [operators/_registry.py, operators/mini_flash_attention/__init__.py, operators/kv_cache/__init__.py, operators/fused_quant/__init__.py, operators/gemm/__init__.py, operators/quant_fp8/__init__.py, myvllm/engine/kv_backend.py, myvllm/quant/backend.py, myvllm/layers/w4a16_triton.py]
  symbols: [OperatorSpec, Entry, iter_operators, QuantizedKVBackend, paged_prefill_quantized_cuda, paged_decode_quantized_cuda_auto, fp8_gemm_triton_epilogue, w4a16_gemm]
  test_paths: [tests/kernels/test_operator_registry.py, tests/engine/kv_cache/test_backend_capability_matrix.py, tests/kernels/test_paged_prefill_quantized_cuda.py, tests/kernels/test_paged_decode_quantized_cuda.py, tests/kernels/test_fp8_gemm.py]
  invariants: [后端由调用方或明确 Config 字段选择，注册表不提供自动 fallback。, 8-bit KV payload 与逐 token 逐 KV head 的 FP32 scale 同槽绑定。, CUDA 量化分页 KV 只有正确性与 standalone CUDA graph 证据，不构成端到端性能结论。, W4A16 不属于 operators 多后端注册体系。]
  validation_commands: [uv run pytest tests/kernels/test_operator_registry.py -q]
---

# 算子抽象、后端注册与生产接线

`operators/` 是 attention、producer-fused/per-token 量化、INT8/FP8 GEMM 与 KV cache store/dequant 的实现事实源；`myvllm/` 负责通过 [KV backend](../architecture/kv-cache.md)、[量化方案解析](../quantization/w8a8.md)和模型层接线。W4A16 是例外：唯一实现固定在 `myvllm/layers/w4a16_triton.py`，不属于 `operators/` 多后端体系。

## 三层结构：抽象、后端、kernel

1. **算子抽象**：`operators/_registry.py` 定义 `OperatorSpec`、`Entry` 与固定后端槽位 `pytorch/triton/cuda/cutlass/cute`。每个算子族 `__init__.py` 导出 `SPEC`，声明入口角色：`oracle`、`production`、`study` 或 `eval`。
2. **后端包**：如 `operators/mini_flash_attention/cuda/`、`operators/gemm/triton/`。后端目录按实现手段划分，不代表快慢或成熟度；同一 `pytorch/` 可同时含 oracle 和 `torch._scaled_mm` 生产候选。
3. **具体 kernel**：后端包中的 `kernel.py`、Triton JIT 函数或 `csrc/`。CUDA extension 延迟到第一次调用才编译；顶层 import 与 `iter_operators()` 不应触发 nvcc。

`OPERATOR_PACKAGES` 当前只含 `fused_quant`、`gemm`、`kv_cache`、`mini_flash_attention`、`quant_fp8`。`tests/kernels/test_operator_registry.py` 校验注册声明、磁盘后端和惰性导入边界。注册表是能力与角色的事实源，**不是自动 dispatch 入口**；生产选择仍由 `Config`、`build_kv_backend()` 或 `resolve_linear_backend()` 显式完成。

## 算子族与生产边界

| 算子族 | 共同契约 | 引擎生产接线 | 对照与边界 |
|---|---|---|---|
| `mini_flash_attention` | `q:[T,Hq,D]`；分页 KV `[B,S,Hkv,D]`；`block_tables` 与长度张量为 `int32` | 默认 Triton；`attention_backend="cuda"` 显式走 CUDA；FlashAttention 仅 FP16/BF16 对照 | PyTorch 主要作 oracle；CUDA 的固定 split 入口为 study |
| `fused_quant` | FP16/BF16 producer 或已物化激活 → A8 payload + 逐 token FP32 scale；全零行 scale 为 1 | INT8/FP8 的 Triton per-token、RMSNorm 融合、SwiGLU 融合 | CUDA 当前是 study，不因 Triton 不可用而接管 |
| `gemm` | `a:int8[M,K]`、`b:int8[N,K]`，逐行/逐输出通道 FP32 scale，INT32 累加 | `operators.gemm.triton.int8_gemm` | PyTorch oracle；CUDA/CUTLASS/CuTe 是显式 study |
| `quant_fp8` | `a/b:float8_e4m3fn`，布局仍为 `[M,K]` 与 `[N,K]`；scale 分别 `[M]`、`[N]` FP32，FP32 累加 | `torch._scaled_mm` 或 Triton 尾声，由 `w8a8_fp8_gemm_backend` 明确选择 | CUDA/CUTLASS/CuTe 不参加引擎 `auto_probe` |
| `kv_cache` | 单层 payload `[B,S,Hkv,D]`；scale `[B,S,Hkv] float32`；同槽、同生命周期 | Triton 或显式 CUDA store；attention consumer 在 `mini_flash_attention` | materialize/dequant 是评测入口，不是生产 attention |

## 注意力与分页 KV 执行图

```mermaid
flowchart TD
    Config["Config 的 KV dtype 与 attention backend"] --> Build["build_kv_backend"]
    Build --> Fresh{"fresh prefill"}
    Fresh -->|是| Varlen["原精度 K 和 V 进入 Triton varlen"]
    Fresh -->|否且 Triton| TConsumer["Triton 分页量化 consumer"]
    Fresh -->|否且 CUDA| CConsumer["CUDA 分页量化 consumer"]
    Build --> Store{"写入后端"}
    Store -->|Triton| TStore["quantize_and_scatter_per_token_head"]
    Store -->|CUDA| CStore["store_int8 或 store_fp8"]
    TStore --> Cache["payload 与 FP32 scale 页"]
    CStore --> Cache
    Cache --> TConsumer
    Cache --> CConsumer
```

图示体现格式和消费端是正交的显式字段。fresh prefill 使用本轮原精度 K/V，是固定语义分支；分页 prefill/decode 才读取量化页。

`attention_backend="cuda"` 已接通以下路径：

- FP16/BF16：`store_fp16`、`flash_attn_varlen_func_cuda`、`flash_attn_with_kvcache_cuda`。
- INT8/FP8：`store_int8`/`store_fp8`；`paged_prefill_quantized_cuda` 直接消费 payload、FP32 scale 页和 block table，不物化 dense KV；decode 分别走 `paged_decode_quantized_cuda_auto` 与 `paged_decode_quantized_fp8_cuda_auto`，可按宿主已知最大上下文选择 split-K。
- CUDA 量化路径为 **correctness-first**。现有证据覆盖算子与引擎正确性、乱序块表、边界页和 standalone kernel CUDA graph capture/replay；没有端到端性能结论。性能主张必须进入[三层性能归因](../profiling/benchmarks.md)。

## W8A8 INT8 与 FP8 GEMM

[正式 W8A8](../quantization/w8a8.md)先由 `QuantScheme` 匹配执行方案，再由 `resolve_linear_backend()` 接线：

- `W8A8_INT8` 固定解析到 `operators.gemm.triton.int8_gemm`。
- `W8A8_FP8` 的 Config 字段 `w8a8_fp8_gemm_backend` 可取 `auto_probe`、`scaled_mm`、`triton_epilogue`。显式后端不可用时直接报错；`auto_probe` 在真实 `(N,K,out_dtype)` 与预设 M 点上测量两个生产候选，并缓存决策。
- `scaled_mm` 仅接受 BF16 输出且 K、N 均整除 16；FP16 输出会显式拒绝。Triton 尾声支持 FP16/BF16 输出。CUDA/CUTLASS/CuTe FP8 GEMM 虽有正确性测试，但未加入该引擎选择面。

## W4A16 的例外边界

W4A16 唯一生产实现是 `myvllm.layers.w4a16_triton.w4a16_gemm`，由 `myvllm/layers/linear.py` 模块级导入。契约为 `qweight:int32[K/8,N]`、`scales:[K/group_size,N]`、FP16/BF16 激活；每个 int32 低位优先保存 8 个 int4，固定零点为 8。packed 权重当前断言 TP=1。Marlin、`w4a16_backend`、`marlin` extra 和 `operators/w4a16/` 均不存在；详见[其他量化路径](../quantization/other-paths.md)。

## 失败语义

- 未知 backend、未注册格式、dtype/shape/layout 不符、CUDA 冻结工作点不满足时显式报错，不切换实现。
- 量化 KV 与 `flash_attn` 的组合由 `build_kv_backend()` 拒绝。
- CUDA extension 在首次 kernel 调用时构建；构建依赖缺失是显式失败，不能被 Triton 掩盖。
- FP8 `auto_probe` 是用户选择的测量型 dispatch，不是失败回退。磁盘缓存损坏只导致重新测量；显式指定的 `scaled_mm` 或 `triton_epilogue` 仍严格执行。

## 扩展配方

新增算子入口时，先在 owning 算子族的 backend 包实现并导出，再更新该族 `SPEC` 的角色和边界；若增加新算子族，还须更新 `_registry.py` 的 `OPERATOR_PACKAGES`。接入引擎时必须继续更新实际 consumer（例如 `kv_backend.py` 或 `quant/backend.py`）、Config 验证、模型层 import 与聚焦测试。算子 oracle 通过只证明数学，注册测试证明交付声明，真实消费测试才证明 shipped surface。

```bash
# CPU：注册、角色与惰性导入
uv run pytest tests/kernels/test_operator_registry.py -q

# 条件性 GPU：CUDA 量化 KV 的完整消费面
uv run pytest tests/engine/kv_cache/test_backend_capability_matrix.py tests/kernels/test_paged_prefill_quantized_cuda.py tests/kernels/test_paged_decode_quantized_cuda.py -q

# 条件性 GPU：INT8/FP8 GEMM
uv run pytest tests/kernels/test_int8_gemm.py tests/kernels/test_fp8_gemm.py -q
```