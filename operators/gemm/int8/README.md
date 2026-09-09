# operators/gemm/int8 — W8A8 INT8 GEMM

`C[m][n] = (sum_k A[m][k] * B[n][k]) * a_scale[m] * b_scale[n]`

INT8×INT8→INT32 GEMM，反量化融进 epilogue，是 W8A8 线性层
（`myvllm/layers/linear.py`）的矩阵乘核心。

## Backend

四方对拍，全部独立对齐 `pytorch/baseline.py` 的 float64 精确整数 oracle，互相不当
oracle。

| Backend    | 实现                        | 依赖                            |
| ---------- | --------------------------- | ------------------------------- |
| `pytorch/` | float64 精确整数            | torch                           |
| `triton/`  | Triton DSL + autotune       | triton                          |
| `cuda/`    | 手写 `__dp4a` 实现          | nvcc                            |
| `cutlass/` | CUTLASS IMMA + EVT epilogue | `third_party/cutlass` submodule |

三个 GPU backend 是同一数学契约的平级实现，均可由 `Config.w8a8_int8_gemm_backend`
（`triton` / `cuda` / `cutlass`）显式选择；`operator_backend` 预设 `cuda`、`cutlass`
把 INT8 GEMM 指向 `cutlass/`，手写 `cuda/` 需显式指定。选择完全由调用方决定，
`myvllm/quant/backend.py` 不做静默回退。

## CUTLASS 约束

EVT 使用 128-bit 向量化访存，要求 K 为 16 的整数倍。非对齐 K 会在
`can_implement` 阶段显式拒绝；Qwen3 / Qwen3.5 线性层的实际 K 都满足该约束。

## 运行正确性对拍

```bash
git submodule update --init third_party/cutlass
uv run --with ninja pytest tests/kernels/test_int8_gemm.py -q
```

`tests/kernels/test_int8_gemm.py` 覆盖三个 GPU backend 与 oracle 的对拍、Triton autotune
分桶、CUDA graph 捕获与 CUTLASS tile 间逐位等价；非连续 scale 的入口拒绝在
`tests/kernels/test_kernel_input_contracts.py`（`tests/` 本地保留、不入库）。
