# operators/gemm — W8A8 INT8 GEMM

`C[m][n] = (sum_k A[m][k] * B[n][k]) * a_scale[m] * b_scale[n]`

INT8×INT8→INT32 GEMM，反量化融进 epilogue，是 W8A8 线性层
（`myvllm/layers/linear.py`）的矩阵乘核心。

## Backend

五方对拍，全部独立对齐 `pytorch/baseline.py` 的 float64 精确整数 oracle，互相不当
oracle。

| Backend    | 实现                                      | 依赖                            |
| ---------- | ----------------------------------------- | ------------------------------- |
| `pytorch/` | float64 精确整数                          | torch                           |
| `triton/`  | Triton DSL + autotune                     | triton                          |
| `cuda/`    | 手写 `__dp4a` 实现                        | nvcc                            |
| `cutlass/` | CUTLASS IMMA + EVT epilogue               | `third_party/cutlass` submodule |
| `cute/`    | C++ CuTe IMMA（SM80+ 固定 64x64x64 tile） | `third_party/cutlass` submodule |

`cuda/`、`cutlass/` 与 `cute/` 是同一数学契约的平级实现，不接入生产 backend 选择面。

## CUTLASS 约束

EVT 使用 128-bit 向量化访存，要求 K 为 16 的整数倍。非对齐 K 会在
`can_implement` 阶段显式拒绝；Qwen3-4B 的实际 K 满足该约束。

## 运行正确性对拍

```bash
git submodule update --init third_party/cutlass
uv run python operators/gemm/test.py
uv run python operators/gemm/test.py --backends pytorch,triton
```

`cute/` 不接入 `operators/gemm/test.py` 这个 CLI 入口，其正确性对拍在
`tests/kernels/test_int8_gemm.py`（oracle 对拍、tile 对齐拒绝、CUDA graph 捕获）。