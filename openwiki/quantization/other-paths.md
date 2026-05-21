---
type: 量化参考路径
title: 在线 INT8、W4A16 与量化数学参考
description: 区分在线 INT8 对照、仅由项目内 Triton 实现的 W4A16 推理，以及 RTN/SmoothQuant 数学参考实现与正式 W8A8 的边界。
tags: [quantization, int8, w4a16, oracle]
openwiki:
  roles: [domain, integration]
  change_kinds: [quantization, backend]
  source_paths: [myvllm/layers/linear.py, myvllm/layers/w4a16_triton.py, myvllm/quant/rtn.py, myvllm/quant/smoothquant.py]
  symbols: [LinearBase, w4a16_gemm, quant_per_channel, quant_per_token]
  test_paths: [tests/quantization/test_rtn_quant.py, tests/quantization/test_smoothquant.py, tests/quantization/test_w4a16_linear.py, tests/kernels/test_w4a16.py]
  invariants: [W4A16 只有项目内 Triton 实现且 packed 权重当前仅支持 TP=1。, RTN 与 SmoothQuant 仅作数学参考，不是正式 W8A8 工件血缘。]
  validation_commands: [uv run pytest tests/quantization/test_w4a16_linear.py tests/kernels/test_w4a16.py -q]
---

# 在线 INT8、W4A16 与量化数学 oracle

这些路径与[正式 W8A8](w8a8.md)并存，但职责不同。任何改动都不得把它们表述为 compressed-tensors W8A8 的生产来源、兼容替代或静默 fallback。

| 模式/模块 | 实际行为 | 边界 |
|---|---|---|
| `quantization="int8"` | 先加载 FP Linear，再由 `quant_per_channel` 在线变成 int8 权重；每次 Linear 输入由 `quant_per_token` 动态 A8 | 对照路径；不是受 schema/manifest 保护的离线 W8A8 工件 |
| `quantization="w4a16"` | 加载 GPTQ packed int4 `[K/8,N]` 与 group scale `[K/group_size,N]`，FP16/BF16 激活；`LinearBase` 直接调用 `myvllm.layers.w4a16_triton.w4a16_gemm` | 独立权重仅量化路径；packed 权重分片未实现，loader 明确断言 TP=1 |
| `myvllm/quant/rtn.py` | RTN 量化/反量化公式 | 数学 oracle，不进入真实 W8A8 引擎血缘 |
| `myvllm/quant/smoothquant.py` | 收集激活、计算 scale、fold RMSNorm/Linear | 校准和数学对拍；不是生产 loader 或执行路径 |

W4A16 没有后端选择层：当前 checkout 的 `myvllm/layers/linear.py` 在模块加载时硬导入 `myvllm.layers.w4a16_triton.w4a16_gemm`，且文件树中不存在 `operators/w4a16/`。它在概念上是与 attention、量化、GEMM、KV cache 并列的算子族，但当前固定 Triton kernel 不属于 `operators/` 的平级后端目录，也没有独立 PyTorch production/oracle 包。Marlin 已整体删除，`Config` 中不存在 `w4a16_backend`，`pyproject.toml` 也没有 `marlin` extra；因此不得恢复“可选 Marlin”口径，也不得在 Triton 不可用时静默切换。若未来迁入 `operators/w4a16/triton/`，还必须同步修改 `linear.py` 的消费 import、包交付面和两层测试，不能只移动 kernel。算子边界见[算子子系统](../operators/overview.md)。

RTN/SmoothQuant 的测试应与 W8A8 loader 测试分开解释：前者证明量化公式、fold 范围或数值对齐，后者才证明正式产物能被严格加载并走真实 INT8 GEMM。修改 W4A16 时同时检查 packed `[K/8,N]` 布局、group size 128、Linear loader 接线和 TP=1 失败语义；算子测试通过不等于模型层交付面已通过。

```bash
# 数学参考路径
uv run pytest tests/quantization/test_rtn_quant.py tests/quantization/test_smoothquant.py tests/quantization/test_quant.py -q

# W4A16 算子与模型层接线
uv run pytest tests/kernels/test_w4a16.py tests/quantization/test_w4a16_linear.py -q
```