# operators/gemm — W8A8 INT8 GEMM

`C[m][n] = (sum_k A[m][k] * B[n][k]) * a_scale[m] * b_scale[n]`

INT8×INT8→INT32 GEMM，反量化融进 epilogue，是 W8A8 线性层（`myvllm/layers/linear.py`）
的矩阵乘核心。完整数据契约、生命周期与迁移背景见
`docs/superpowers/specs/2026-08-15-operators-kernels-full-migration-design.md` §2.2/§7.2。

## Backend

四方对拍，全部独立对齐 `pytorch/baseline.py` 的 float64 精确整数 oracle，互相不当
oracle（`.claude/rules/kernels.md`）。

| Backend | 实现 | 依赖 | 说明 |
|---|---|---|---|
| `pytorch/` | float64 精确整数 | torch | oracle，非生产路径 |
| `triton/` | Triton DSL + autotune | triton | **生产默认**（`myvllm/layers/linear.py`） |
| `cuda/` | 12 级手写优化阶梯（标量 → `__dp4a`，无 tensor core） | nvcc | 与 sm_89 上的 `SGEMM_CUDA` 阶梯同构，详见 `cuda/kernel.py` 的 `KERNEL_LADDER` |
| `cutlass/` | tensor core (IMMA, `mma.m16n8k32.s8`) + EVT epilogue | `third_party/cutlass` submodule | 见下方约束 |

`cuda/` 与 `cutlass/` 是同一数学契约的两条平级路线（手写 PTX/dp4a vs. CUTLASS 模板 +
tensor core），不是彼此的优化版本；两者目前都**不接入生产 backend 选择面**
（spec §4 非目标），只在各自 correctness/benchmark 里证明正确性。

## `cutlass/` 的已知约束

EVT（epilogue visitor tree）用 128-bit 向量化访存，要求 **K 是 16 元素的整数倍**——
这是 tensor core int8 mma 的对齐要求，与 vLLM 等生产 CUTLASS kernel 一致，不是没做完。
非对齐 K 会在 `can_implement` 阶段被拒绝并抛 `RuntimeError`（`test.py` 的
`misaligned_k_raises` 用例专门验证这条路径显式报错、不返回错误结果）。Qwen3-4B 的
全部实际 K（hidden 2560、o_proj 输入 4096、down_proj 输入 9728）都满足这个约束。

需要先初始化 submodule：

```bash
git submodule update --init third_party/cutlass
```

## 运行

```bash
git submodule update --init third_party/cutlass   # cutlass backend 需要

uv run python operators/gemm/test.py                          # 四方 correctness
uv run python operators/gemm/test.py --backends pytorch,triton  # 缺 CUDA/CUTLASS 环境

./operators/gemm/cuda/build.sh                                # 预编译，避免首次 nvcc 计入 benchmark
./operators/gemm/cutlass/build.sh
uv run python operators/gemm/benchmark.py
```

`benchmark.py` 按 Qwen3-4B 的三档真实 K 扫描 M（decode 到 prefill 量级），报
TFLOPs/s；只打印结果，不写 `results/`——写 `results/` 前按
`.claude/rules/docs-results.md` 的复现要求补齐环境与方法说明。
