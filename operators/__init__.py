"""独立算子实现与多 backend 对照入口。

`operators/` 是全部算子（attention、producer-fused quantization、通用 per-token
量化、W8A8 INT8 GEMM、W4A16、KV cache store/dequant）的**唯一实现事实源**；
`myvllm/` 只负责引擎接线（调度、KV 生命周期、层组装）。`myvllm/kernels/` 已整体删除
（见 `docs/superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md`）。
这样拆分是为了让每个算子都能脱离引擎单独对拍和测速——`operators/*/test.py` 证明算法
本身正确，`tests/` 证明引擎确实走到了这条路径，两者职责不重叠。

Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除，不是本包搬迁范围——
W4A16 的 CUDA/CUTLASS backend（若后续新增）都是项目自己的实现，不是包一层外部 kernel。

`operators/gemm/`、`operators/w4a16/` 的 CUDA/CUTLASS backend、`operators/kv_cache/`
的 CUDA backend（须复现 `PagedEviction` 依赖的 `score_sum` 统计）仍是未完成的后续
子任务，不在本次迁移已验收范围内。
"""
