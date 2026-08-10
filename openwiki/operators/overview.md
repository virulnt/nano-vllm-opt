---
type: 算子架构
title: 算子抽象、后端实现与生产接线
description: 说明 operators/ 的算子族边界、PyTorch/Triton/CUDA/CUTLASS/CuTe 平级显式后端、独立对拍框架，以及注意力、量化、INT8/FP8 GEMM 与 KV Cache 的张量和失败契约。
tags: [operators, triton, cuda, attention, gemm, quantization]
openwiki:
  roles: [architecture, integration]
  change_kinds: [operator-contract, backend, kv-contract]
  source_paths: [operators/_harness.py, operators/mini_flash_attention/__init__.py, operators/kv_cache/__init__.py, operators/fused_quant/__init__.py, operators/gemm/__init__.py, operators/quant_fp8/__init__.py, myvllm/engine/kv_backend.py, myvllm/quant/backend.py, myvllm/layers/w4a16_triton.py]
  symbols: [Case, Report, QuantizedKVBackend, paged_prefill_quantized_cuda, paged_decode_quantized_cuda_auto, fp8_gemm_triton_epilogue, w4a16_gemm]
  test_paths: [operators/mini_flash_attention/test.py, operators/fused_quant/test.py, operators/gemm/test.py, operators/kv_cache/test.py, tests/engine/kv_cache/test_backend_capability_matrix.py, tests/kernels/test_paged_prefill_quantized_cuda.py, tests/kernels/test_paged_decode_quantized_cuda.py, tests/kernels/test_fp8_gemm.py]
  invariants: [后端由调用方或明确 Config 字段选择，算子包不提供自动 fallback。, 8-bit KV payload 与逐 token 逐 KV head 的 FP32 scale 同槽绑定。, CUDA 量化分页 KV 只有正确性与 standalone CUDA graph 证据，不构成端到端性能结论。, W4A16 当前只有项目内 Triton 实现且不属于 operators 多后端目录。]
  validation_commands: [uv run python operators/mini_flash_attention/test.py --backends pytorch,triton]
---

# 算子抽象、后端实现与生产接线

`operators/` 是注意力、producer-fused/逐 token 量化、INT8/FP8 GEMM 与 KV Cache 写入/反量化的实现事实源；`myvllm/` 通过 [KV backend](../architecture/kv-cache.md)、[量化方案解析](../quantization/w8a8.md)和[模型层](../model/layers.md)把这些实现接入引擎。W4A16 是同级算子族，但当前 checkout 的唯一 kernel 位于 `myvllm/layers/w4a16_triton.py`，由 `linear.py` 直接消费，尚未迁入 `operators/` 后端目录。

## 三层结构：契约、后端、kernel

1. **算子族契约**：每个族的 `__init__.py` 记录共同 dtype、shape、layout 和后端能力，并以 PEP 562 惰性暴露后端子包。当前源码**没有**集中式 `operators/_registry.py`、`OperatorSpec`、`SPEC` 或自动注册发现机制；包级 docstring、具体导出、独立测试和真实 consumer 共同构成可核验边界。
2. **后端包**：`pytorch/`、`triton/`、`cuda/` 以及部分 GEMM 的 `cutlass/`、`cute/` 是平级实现。PyTorch 通常担当独立数学 oracle；Triton 是主要生产实现；CUDA 只有在调用方或 `Config` 明确选择时可达。目录存在不等于已被引擎消费，也不表示性能优先级。
3. **具体 kernel**：后端包中的 `kernel.py`、Triton JIT 函数和 `csrc`/`.cu` 文件拥有 launch、tile、对齐与硬件约束。CUDA extension 延迟到首次调用才构建；仅导入算子族不应触发 nvcc。

`operators/_harness.py` 的 `Case`、`Report`、`time_op()` 为算子本地 `test.py` 和其中的计时报告提供薄框架。默认存在跳过项时返回非零，只有显式 `--allow-skip` 才允许跳过后成功，避免缺 GPU 或缺 extension 被误报为通过。该框架证明算子实现间的数值关系；`tests/` 仍负责证明 [引擎执行路径](../architecture/engine.md)确实调用目标后端。

## 算子族与生产边界

| 算子族 | 共同契约 | 引擎生产接线 | 对照与边界 |
|---|---|---|---|
| `mini_flash_attention` | `q:[T,Hq,D]`；分页 KV `[B,S,Hkv,D]`；`block_tables` 与长度张量为 `int32` | 默认 Triton；`attention_backend="cuda"` 显式走 CUDA；FlashAttention 仅 FP16/BF16 对照 | PyTorch 是 oracle；CUDA 的量化 prefill/FP8 路径定位为正确性优先 |
| `fused_quant` | FP16/BF16 producer 或已物化激活 → A8 payload + 逐 token FP32 scale；全零行 scale 为 1 | INT8/FP8 的 Triton 逐 token、RMSNorm 融合、SwiGLU 融合 | CUDA 是显式对拍实现，不因 Triton 不可用而接管 |
| `gemm` | `a:int8[M,K]`、`b:int8[N,K]`，逐行/逐输出通道 FP32 scale，INT32 累加 | `operators.gemm.triton.int8_gemm` | PyTorch oracle；CUDA 为单一 `__dp4a` block-tiling kernel，host 按 M 选 tile；CUTLASS/CuTe 仍须直接选择，CUTLASS 对 K 有对齐约束 |
| `quant_fp8` | `a/b:float8_e4m3fn`，布局为 `[M,K]` 与 `[N,K]`；scale 分别 `[M]`、`[N]` FP32，FP32 累加 | `torch._scaled_mm` 或 Triton 尾声，由 `w8a8_fp8_gemm_backend` 明确选择 | CUDA/CUTLASS/CuTe 不参加引擎 `auto_probe` |
| `kv_cache` | 单层 payload `[B,S,Hkv,D]`；scale `[B,S,Hkv] float32`；同槽、同生命周期 | Triton 或显式 CUDA 写入；attention consumer 在 `mini_flash_attention` | materialize/dequant 是评测入口，不是生产 attention |
| W4A16 | `qweight:int32[K/8,N]`、`scales:[K/group_size,N]`、FP16/BF16 激活，固定零点 8 | `LinearBase` 直接调用 `myvllm.layers.w4a16_triton.w4a16_gemm` | 唯一 Triton 实现，packed 权重断言 TP=1；无 Marlin、无后端字段 |

PyTorch、Triton、CUDA 是平级的**显式实现选择**，没有“目标实现失败后换另一个”的分派。算子族本身也不提供自动择优 wrapper；实际生产选择由 `build_kv_backend()`、`resolve_linear_backend()` 或直接 import 决定。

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

图示体现格式和消费端是正交的显式字段。fresh prefill 使用本轮原精度 K/V 并固定走 Triton varlen，这是执行图的语义分支，不是 CUDA 失败后的回落；prefix/chunked paged prefill 与 decode 才读取量化页。

`attention_backend="cuda"` 已接通以下路径：

- FP16/BF16：`store_fp16`、`flash_attn_varlen_func_cuda`、`flash_attn_with_kvcache_cuda`。
- INT8/FP8：`store_int8`/`store_fp8`；`paged_prefill_quantized_cuda` 直接消费 payload、FP32 scale 页和 block table，不物化 dense KV；decode 分别走 `paged_decode_quantized_cuda_auto` 与 `paged_decode_quantized_fp8_cuda_auto`，可按宿主已知最大上下文选择 split-K。
- CUDA 量化路径为**正确性优先**。现有证据覆盖算子与引擎正确性、乱序块表、边界页和 standalone kernel CUDA graph capture/replay；没有端到端性能结论。性能主张必须进入[三层性能归因](../profiling/benchmarks.md)。

## W8A8 INT8 与 FP8 GEMM

[正式 W8A8](../quantization/w8a8.md)先由 `QuantScheme` 匹配执行方案，再由 `resolve_linear_backend()` 接线：

- `W8A8_INT8` 固定解析到 `operators.gemm.triton.int8_gemm`。
- `W8A8_FP8` 的 Config 字段 `w8a8_fp8_gemm_backend` 可取 `auto_probe`、`scaled_mm`、`triton_epilogue`。显式后端不可用时直接报错；`auto_probe` 是用户明确选取的测量型路由，在真实 `(N,K,out_dtype)` 与预设 M 点上测量两个生产候选并缓存决策，不是失败回退。
- `scaled_mm` 仅接受 BF16 输出且 K、N 均整除 16；FP16 输出会显式拒绝。Triton 尾声支持 FP16/BF16 输出。CUDA/CUTLASS/CuTe FP8 GEMM 即使有独立正确性实现，也未加入该引擎选择面。

## W4A16 的当前边界

当前 checkout 中不存在 `operators/w4a16/`。W4A16 唯一生产实现是 `myvllm.layers.w4a16_triton.w4a16_gemm`，由 `myvllm/layers/linear.py` 模块级硬导入。契约为 `qweight:int32[K/8,N]`、`scales:[K/group_size,N]`、FP16/BF16 激活；每个 int32 低位优先保存 8 个 int4，固定零点为 8。packed 权重当前断言 TP=1。Marlin、`w4a16_backend` 与 `marlin` extra 均不存在，详见[其他量化路径](../quantization/other-paths.md)。

仓库 brief 提到的 `operators/w4a16/triton/` 与当前文件树不一致，因此不能把该路径写成已交付面；若未来迁移，必须同时改 `linear.py` 的消费 import、打包发现、算子本地对拍与模型层测试，而不是只移动 kernel 文件。

## 失败语义与变更配方

- 未知 backend、格式或 dtype/shape/layout 不符，以及 CUDA 冻结工作点不满足时显式报错，不切换实现。
- 量化 KV 与 `flash_attn` 的组合由 `build_kv_backend()` 拒绝；CUDA extension 构建依赖缺失也不能被 Triton 掩盖。
- CUDA GEMM 的维护点是 `operators/gemm/cuda/int8_gemm.cu` 与 `kernels/dp4a_blocktiling.cuh`：`int8_gemm()` 不接受版本选择参数，launcher 按 M 在 64×64 与 128×128 tile 间选择；不得重新引入面向调用方的教学版本阶梯或自动回落。它要求 CUDA、sm_61+、同设备连续的 int8 `a/b` 与 FP32 scale，输出只支持 FP16/BF16；契约不成立即报错。
- 新增后端时，在算子族后端目录实现并由该族 `__init__.py` 惰性暴露，更新直接调用具体 backend 的本地 `test.py`；若需要进入引擎，还必须更新 `kv_backend.py`、`quant/backend.py` 或模型层的实际 consumer、Config 校验和 `tests/` 的接线测试。
- 内部数学正确不等于交付面正确：算子本地 oracle 对拍验证 kernel；真实 consumer import、配置选路和引擎测试才验证用户可达路径。只有更改性能声明时，才进一步执行[性能分析](../profiling/benchmarks.md)的算子→引擎→端到端链条。

```bash
# 条件性 GPU：算子本地直接对拍；无 CUTLASS 时显式只选 PyTorch/Triton
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton
uv run python operators/fused_quant/test.py --backends pytorch,triton
uv run python operators/gemm/test.py --backends pytorch,triton
uv run python operators/kv_cache/test.py --backends pytorch,triton

# 条件性 GPU：CUDA 量化 KV 的引擎消费面
uv run pytest tests/engine/kv_cache/test_backend_capability_matrix.py tests/kernels/test_paged_prefill_quantized_cuda.py tests/kernels/test_paged_decode_quantized_cuda.py -q

# 条件性 GPU：INT8/FP8 GEMM
uv run pytest tests/kernels/test_int8_gemm.py tests/kernels/test_fp8_gemm.py -q
```
