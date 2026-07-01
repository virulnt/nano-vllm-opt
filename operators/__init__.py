"""独立算子实现与多 backend 对照入口。

`operators/` 是 attention、producer-fused quantization、通用 per-token 量化、W8A8
INT8 GEMM 与 KV cache store/dequant 的**唯一实现事实源**；
`myvllm/` 只负责引擎接线（调度、KV 生命周期、层组装）。`myvllm/kernels/` 已整体删除
（见 `.superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md`）。
这样拆分是为了让每个算子都能脱离引擎单独对拍和测速——`operators/*/test.py` 证明算法
本身正确，`tests/` 证明引擎确实走到了这条路径，两者职责不重叠。

W4A16 的唯一 Triton 生产实现固定在 `myvllm/layers/w4a16_triton.py`，不属于本包的
多后端算子族。Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除。

`operators/gemm/` 的 CUDA/CUTLASS backend 已实现。
`operators/kv_cache/` 的 CUDA backend（含
`PagedEviction` 依赖的 `score_sum` 统计）与 `operators/mini_flash_attention/cuda/`
的原生 CUDA 融合量化 decode（INT8 的 `paged_decode_quantized*` 与 FP8 的
`paged_decode_fp8*` 均有单核 + split-K + LSE 归并；FP8 仍为 correctness-first）均已实现，
见 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`；INT8/FP8 的分页
prefill 均已接入 correctness-first CUDA kernel，尚无性能结论。

每个算子族支持哪些后端、各入口承担什么角色，以 `operators/_registry.py` 与各族
`SPEC` 为准；`iter_operators()` 一次取全。
"""

from operators._registry import iter_operators

__all__ = ["iter_operators"]
