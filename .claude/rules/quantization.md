---
paths:
  - "myvllm/quant/**/*.py"
  - "myvllm/utils/loader.py"
  - "myvllm/config.py"
  - "myvllm/preflight.py"
  - "tests/quantization/**/*.py"
  - "tests/distributed/test_tp_quant_equivalence.py"
---

# 量化产物与加载规则

## 血缘分离

| 路径 | 产物 | `quantization` | 角色 |
| --- | --- | --- | --- |
| 真实引擎 W8A8-INT8 | compressed-tensors `int-quantized` | `w8a8_int8` | 运行路径 |
| 真实引擎 W8A8-FP8 | compressed-tensors `float-quantized` | `w8a8_fp8` | 运行路径 |
| nano-native | `myvllm/quant/rtn.py`、`smoothquant.py`、`quantization="int8"` | `int8` | 数学 oracle 与对拍 |

`myvllm/preflight.py`（由 `Config.__post_init__` 调用）从 `config.json.quantization_config.format` 经
`FORMAT_TO_EXECUTION_PLAN` 判定唯一合法的执行模式；显式传入不匹配的模式必须报错。
INT8 与 FP8 是不同产物，任何比较不得用一条血缘代替另一条。

## 约束

- 不新增自研导出格式或绕过 compressed-tensors 加载判定的分支。
- `lm_head` 不量化；改动会改变既有数值契约。
- W4A16 只有 `myvllm/layers/w4a16_triton.py` 的固定 Triton 实现，没有 backend fallback。
- `w8a8_dispatch_profile` / `w8a8_dispatch_strict` 只接受 `w8a8_int8`。
- `w8a8_fp8_gemm_backend` 只接受显式后端名（`scaled_mm`/`triton_epilogue`/`cutlass`/`cuda`），
  运行时不做实测选路；`triton` 预设固定解析为 `triton_epilogue`，`cutlass` 预设固定解析为
  `cutlass`，backend 之间的取舍由离线 `tests/benchmarks/gemm_backend.py` 决定。

## 结论边界

PPL 和数学 oracle 不能证明真实 INT8×INT8 引擎路径的质量；没有独立实测时只能写“未覆盖”。