"""独立算子实现与多 backend 对照入口。

`operators/` 是全部算子（attention、producer-fused quantization、通用 per-token
量化、W8A8 INT8 GEMM、W4A16、KV cache store/dequant）的**唯一实现事实源**；
`myvllm/` 只负责引擎接线（调度、KV 生命周期、层组装）。`myvllm/kernels/` 已整体删除
（见 `.superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md`）。
这样拆分是为了让每个算子都能脱离引擎单独对拍和测速——`operators/*/test.py` 证明算法
本身正确，`tests/` 证明引擎确实走到了这条路径，两者职责不重叠。

Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除，不是本包搬迁范围——
W4A16 的 CUDA/CUTLASS backend（若后续新增）都是项目自己的实现，不是包一层外部 kernel。

`operators/gemm/` 的 CUDA/CUTLASS 与 `operators/w4a16/` 的 CUDA backend 均已实现；
`w4a16/` 的 CUTLASS 槽在 sm_89 上硬件不可达，理由记在该包的 `SPEC.unsupported`。
`operators/kv_cache/` 的 CUDA backend（含
`PagedEviction` 依赖的 `score_sum` 统计）与 `operators/mini_flash_attention/cuda/`
的原生 CUDA 融合量化 decode（`paged_decode_quantized*`，单核 + split-K + LSE 归并）
均已实现，见 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`；
后者只覆盖 INT8 payload 的 decode 与写入，FP8 与分页 prefill 仍分别显式不支持与
非目标，不是"未实现"，是记录在案的能力边界。

每个算子族支持哪些后端、各入口承担什么角色，以 `operators/_registry.py` 与各族
`SPEC` 为准；`iter_operators()` 一次取全。
"""

from operators._registry import iter_operators

__all__ = ["iter_operators"]
