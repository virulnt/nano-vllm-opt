"""引擎侧的 Triton kernel：KV store/dequant、INT8 GEMM、W4A16/Marlin。

attention 与 producer-fused quantization 已迁到仓库根目录的 `operators/`（见
`docs/superpowers/specs/2026-08-12-operators-extraction-design.md`）；本包不再对它们做
re-export，避免同一算子出现两条 import 路径。需要 attention 请直接用
`operators.attention.triton` / `operators.attention.pytorch` / `operators.attention.cuda`。
"""
