---
type: 算子架构
title: 算子抽象、后端实现与生产接线
description: 说明 operators/ 的算子族边界、由 Config 显式解析的 PyTorch/Triton/CUDA/CUTLASS/CuTe 后端、独立对拍框架，以及注意力、量化、INT8/FP8 GEMM 与 KV Cache 的张量和失败契约。
tags: [operators, triton, cuda, attention, gemm, quantization]
openwiki:
  roles: [architecture, integration]
  change_kinds: [operator-contract, backend, kv-contract]
  source_paths: [operators/_harness.py, operators/mini_flash_attention/__init__.py, operators/kv_cache/__init__.py, operators/fused_quant/__init__.py, operators/gemm/__init__.py, operators/quant_fp8/__init__.py, operators/gdn/__init__.py, operators/w4a16/triton/, myvllm/engine/kv_backend.py, myvllm/quant/backend.py, myvllm/layers/linear.py, myvllm/models/qwen3_5.py]
  symbols: [Case, Report, QuantizedKVBackend, paged_prefill_quantized_cuda, paged_decode_quantized_cuda_auto, fp8_gemm_triton_epilogue, gated_rmsnorm_quantized_fp8]
  test_paths: [operators/mini_flash_attention/test.py, operators/fused_quant/test.py, operators/gemm/test.py, operators/kv_cache/test.py, tests/engine/kv_cache/test_backend_capability_matrix.py, tests/kernels/test_paged_prefill_quantized_cuda.py, tests/kernels/test_paged_decode_quantized_cuda.py, tests/kernels/test_fp8_gemm.py]
  invariants: [后端由调用方或明确 Config 字段选择，算子包不提供自动 fallback。, 8-bit KV payload 与逐 token 逐 KV head 的 FP32 scale 同槽绑定。, CUDA 量化分页 KV 只有正确性与 standalone CUDA graph 证据，不构成端到端性能结论。, W4A16 仅有项目内 Triton 实现，Linear 硬导入且只支持 tp=1；Marlin 已删除。]
  validation_commands: [uv run python operators/mini_flash_attention/test.py --backends pytorch,triton]
---

# 算子抽象、后端实现与生产接线

`operators/` 是注意力、producer-fused/逐 token 量化、INT8/FP8 GEMM、W4A16、GDN 量化与 KV Cache 写入/反量化的实现事实源；`myvllm/` 通过 [KV backend](../architecture/kv-cache.md)、[量化方案解析](../quantization/w8a8.md)和[模型层](../model/layers.md)把这些实现接入引擎。W4A16 仅有项目内 `operators/w4a16/triton/` 实现；`myvllm/layers/linear.py` 对它硬导入并断言 `tp=1`。它是独立于 compressed-tensors W8A8 的量化表面，不能将 W8A8 的 artifact dispatch 或 GEMM backend 选择面套用于它。

## 三层结构：契约、后端、kernel

1. **算子族契约**：每个族的 `__init__.py` 记录共同 dtype、shape、layout 和后端能力，并以 PEP 562 惰性暴露后端子包。当前源码**没有**集中式 `operators/_registry.py`、`OperatorSpec`、`SPEC` 或自动注册发现机制；包级 docstring、具体导出、独立测试和真实 consumer 共同构成可核验边界。
2. **后端包**：`pytorch/`、`triton/`、`cuda/` 以及部分 GEMM 的 `cutlass/`、`cute/` 是平级实现。PyTorch 通常担当独立数学 oracle；Triton、CUDA 与 CUTLASS 是否成为生产路径由 `Config` 的显式字段及其配置期默认解析决定。目录存在不等于已被引擎消费，也不单独表示性能优先级。
3. **具体 kernel**：后端包中的 `kernel.py`、Triton JIT 函数和 `csrc`/`.cu` 文件拥有 launch、tile、对齐与硬件约束。CUDA extension 延迟到首次调用才构建；仅导入算子族不应触发 nvcc。

`operators/_harness.py` 的 `Case`、`Report`、`time_op()` 为算子本地 `test.py` 和其中的计时报告提供薄框架。默认存在跳过项时返回非零，只有显式 `--allow-skip` 才允许跳过后成功，避免缺 GPU 或缺 extension 被误报为通过。该框架证明算子实现间的数值关系；`tests/` 仍负责证明 [引擎执行路径](../architecture/engine.md)确实调用目标后端。

## 算子族与生产边界

| 算子族 | 共同契约 | 引擎生产接线 | 对照与边界 |
|---|---|---|---|
| `mini_flash_attention` | `q:[T,Hq,D]`；分页 KV `[B,S,Hkv,D]`；`block_tables` 与长度张量为 `int32` | `operator_backend="cutlass"` 默认在配置期解析为 CUDA；`"triton"` 或显式 `attention_backend` 决定替代路径；FlashAttention 仅 FP16/BF16 对照 | PyTorch 是 oracle；CUDA 的量化 prefill/FP8 路径定位为正确性优先 |
| `fused_quant` | FP16/BF16 producer 或已物化激活 → A8 payload + 逐 token FP32 scale；全零行 scale 为 1 | `operator_backend="cutlass"` 默认解析为 CUDA；显式 producer 字段或 `"triton"` 选择对应实现 | CUDA 不因 Triton 失败而接管；路径由配置预先固定 |
| `gemm` | `a:int8[M,K]`、`b:int8[N,K]`，逐行/逐输出通道 FP32 scale，INT32 累加 | `w8a8_int8_gemm_backend` 明确选择 Triton、CUDA 或 CUTLASS；默认 `operator_backend="cutlass"` 解析为 CUTLASS | PyTorch oracle；CUDA 为单一 `__dp4a` block-tiling kernel，host 按 M 选 tile；CuTe 未接入该引擎选择面 |
| `quant_fp8` | `a/b:float8_e4m3fn`，布局为 `[M,K]` 与 `[N,K]`；scale 分别 `[M]`、`[N]` FP32，FP32 累加 | `w8a8_fp8_gemm_backend` 明确选择；默认 `operator_backend="cutlass"` 解析为 CUTLASS | `auto_probe` 只测 `scaled_mm` 与 Triton 尾声；CUDA/CUTLASS/CuTe 不参加探测，CuTe 未接入引擎选择面 |
| `w4a16` | W4 权重与 A16 激活的项目内 Triton 契约；具体 layout、shape 与 dtype 以 `operators/w4a16/triton/` 为准 | `myvllm/layers/linear.py` 硬导入；构造时断言 `tp=1` | 没有 `w4a16_backend` 配置面，也没有 Marlin 路径；不得自动改走 W8A8、Marlin 或其他 GEMM |
| `kv_cache` | 单层 payload `[B,S,Hkv,D]`；scale `[B,S,Hkv] float32`；同槽、同生命周期 | Triton 或显式 CUDA 写入；attention consumer 在 `mini_flash_attention` | materialize/dequant 是评测入口，不是生产 attention |
| `gdn` | GDN per-head RMSNorm、gate 与 FP8 per-token 量化；输出 A8 与 FP32 scale | Qwen3.5 的 `Qwen3_5RMSNormGated.forward_quantized()` 显式调用 CUDA 实现 | PyTorch oracle；仅 Qwen3.5 FP8 CUDA producer 的 GDN norm→`out_proj` 已接线，见[Qwen3.5 混合状态](../engine/hybrid-qwen35.md) |

PyTorch、Triton、CUDA、CUTLASS 与 CuTe 在算子层均是平级的**显式实现**；没有在目标实现失败后改走另一个实现的分派。算子族本身不提供自动择优 wrapper。生产选择先由 `Config._resolve_operator_backend()` 在配置期把 `operator_backend`（默认 `"cutlass"`）解析为具体子字段，再由 `build_kv_backend()`、`resolve_linear_backend()` 或固定 direct import 消费：`operator_backend="triton"` 保持 Triton 复现路径；`"cuda"` 和 `"cutlass"` 当前都把 attention/producer 解析为 CUDA、W8A8 GEMM 解析为 CUTLASS。显式传入子字段优先；解析结果写入日志。配置期的声明式默认值不是运行期 fallback，已解析 backend 的 extension、形状或 dtype 不可用仍必须报错。

## 注意力与分页 KV 执行图

```mermaid
flowchart TD
    Config["Config 的 KV dtype 与 attention backend"] --> Build["build_kv_backend"]
    Build --> Fresh{"fresh prefill"}
    Fresh -->|是| Varlen["原精度 K 和 V 进入已选 Triton 或 CUDA varlen"]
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

图示体现格式和消费端是正交的显式字段。fresh prefill 使用本轮原精度 K/V，并按已解析的 `attention_backend` 调用 Triton 或 CUDA varlen；这是执行图的语义分支，不是任一后端失败后的回落。prefix/chunked paged prefill 与 decode 才读取量化页。

`attention_backend="cuda"` 已接通以下路径：

- FP16/BF16：`store_fp16`、`flash_attn_varlen_func_cuda`、`flash_attn_with_kvcache_cuda`。
- INT8/FP8：`store_int8`/`store_fp8`；`paged_prefill_quantized_cuda` 直接消费 payload、FP32 scale 页和 block table，不物化 dense KV；decode 分别走 `paged_decode_quantized_cuda_auto` 与 `paged_decode_quantized_fp8_cuda_auto`，可按宿主已知最大上下文选择 split-K。
- CUDA 量化路径为**正确性优先**。现有证据覆盖算子与引擎正确性、乱序块表、边界页和 standalone kernel CUDA graph capture/replay；没有端到端性能结论。性能主张必须进入[三层性能归因](../profiling/benchmarks.md)。

## W8A8 INT8 与 FP8 GEMM

[正式 W8A8](../quantization/w8a8.md)先由 `QuantScheme` 匹配执行方案，再由 `resolve_linear_backend()` 接线：

- `W8A8_INT8` 的 `w8a8_int8_gemm_backend` 可显式取 `triton`、`cuda`、`cutlass`，分别解析至 `operators.gemm` 的同名后端；默认 `operator_backend="cutlass"` 会解析为 `cutlass`。三者共享 INT8 输入、FP32 scale 和输出 dtype 契约；后端不可用或不满足自身约束时直接报错。
- `W8A8_FP8` 的 `w8a8_fp8_gemm_backend` 可取 `auto_probe`、`scaled_mm`、`triton_epilogue`、`cutlass`、`cuda`。`auto_probe` 只实测 `scaled_mm` 与 `triton_epilogue` 两个候选并缓存按 M bucket 的决策；CUTLASS/CUDA 只能由 Config 显式选择，不会被探测带入默认路径。显式后端不可用时直接报错，`auto_probe` 是用户明确选取的测量型路由，不是失败回退。
- `scaled_mm` 仅接受 BF16 输出且 K、N 均整除 16；FP16 输出会显式拒绝。Triton 尾声支持 FP16/BF16 输出。CuTe 保留为独立对照，未加入引擎选择面。

## GDN 与 W4A16 表面

`operators/gdn/` 是 Qwen3.5 的独立算子族，包含 CUDA `gated_rmsnorm_quant` 与 PyTorch baseline。它只在 `Qwen3_5RMSNormGated.forward_quantized()` 的 W8A8 FP8 CUDA producer 条件满足时接线；其他模型、Triton producer 或未融合模式不会自动改走它。该特性与持久 GDN state 的关系由[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)说明。

W4A16 只有项目内的 `operators/w4a16/triton/` 实现，消费端是 `myvllm/layers/linear.py` 的硬导入，且该路径断言 `tp=1`。它没有 `Config.w4a16_backend` 或等价的可选 backend 字段；调用面不能以配置值在 Triton、Marlin 或其他实现间切换。Marlin 已整体删除，`pyproject.toml` 没有 `marlin` extra。修改 W4A16 时应先从上述 Triton 实现和 Linear 导入点审查，维持 TP=1 的显式拒绝；当前可读测试树未提供可定位的 W4A16 专用测试入口，补充或使用实际同路径测试前不能把其他量化 kernel 对拍冒充为其验证。

## 失败语义与变更配方

- 未知 backend、格式或 dtype/shape/layout 不符，以及 CUDA 冻结工作点不满足时显式报错，不切换实现。
- 量化 KV 与 `flash_attn` 的组合由 `build_kv_backend()` 拒绝；CUDA extension 构建依赖缺失也不能被 Triton 掩盖。
- CUDA INT8 GEMM 的维护点是 `operators/gemm/cuda/int8_gemm.cu` 与 `operators/gemm/cuda/kernels/dp4a_blocktiling.cuh`：`int8_gemm()` 不接受版本选择参数，launcher 按 M 在 64×64 与 128×128 tile 间选择；不得重新引入面向调用方的教学版本阶梯或自动回落。它要求 CUDA、sm_61+、同设备连续的 int8 `a/b` 与 FP32 scale，输出只支持 FP16/BF16；契约不成立即报错。CUTLASS 实现是另一条显式生产选择；修改 tile 或性能主张时先完成[三层性能归因](../profiling/benchmarks.md)，不能直接宣称引擎收益。
- 新增后端时，在算子族后端目录实现并由该族 `__init__.py` 惰性暴露，更新直接调用具体 backend 的本地 `test.py`；若需要进入引擎，还必须更新 `Config` 的合法值和 `_OPERATOR_BACKEND_DEFAULTS`（若它应成为默认取向）、`kv_backend.py`、`quant/backend.py` 或模型层的实际 consumer，以及 `tests/` 的接线测试。W4A16 不是这个可配置 backend 模式：它的既有接线是 `linear.py` 硬导入与 TP=1 断言，不能为了“统一”而虚构 `w4a16_backend` 或 Marlin fallback。
- 内部数学正确不等于交付面正确：算子本地 oracle 对拍验证 kernel；真实 consumer import、配置选路和引擎测试才验证用户可达路径。对 W4A16，交付面检查应至少覆盖 `linear.py` 的实际导入及 TP=1 拒绝。只有更改性能声明时，才进一步执行[性能分析](../profiling/benchmarks.md)的算子→引擎→端到端链条。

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

# 条件性 GPU：Qwen3.5 GDN 与 attention gate producer
uv run pytest tests/kernels/test_gdn_gated_rmsnorm_quant.py tests/kernels/test_attention_gate_quant.py -q
```
