---
type: 量化参考路径
title: 在线 INT8、W4A16 与量化数学 oracle
description: 区分在线 INT8 对照、W4A16 推理和 RTN/SmoothQuant 数学参考实现与正式 W8A8 的边界。
tags: [quantization, int8, w4a16, oracle]
---

# 在线 INT8、W4A16 与量化数学 oracle

这些路径与[正式 W8A8](w8a8.md)并存，但职责不同。任何改动都不得把它们表述为 compressed-tensors W8A8 的生产来源、兼容替代或静默 fallback。

| 模式/模块 | 实际行为 | 边界 |
|---|---|---|
| `quantization="int8"` | 先加载 FP Linear，再由 `quant_per_channel` 在线变成 int8 权重；每次 Linear 输入由 `quant_per_token` 动态 A8 | 对照路径；不是受 schema/manifest 保护的离线 W8A8 工件 |
| `quantization="w4a16"` | 加载 GPTQ packed int4 `[K/8,N]` 与 group scale `[K/group_size,N]`，FP16/BF16 激活 | 独立权重仅量化路径；可选 `triton` 或 `marlin` 后端，显式配置 |
| `myvllm/quant/rtn.py` | RTN 量化/反量化公式 | 数学 oracle，不进入真实 W8A8 引擎血缘 |
| `myvllm/quant/smoothquant.py` | 收集激活、计算 scale、fold RMSNorm/Linear | 校准和数学对拍；不是生产 loader 或执行路径 |

`w4a16_backend` 仅允许 `triton`/`marlin`。Marlin 是可选预编译 Kernel Hub 后端，缺依赖时明确提示安装 `--extra marlin`；Triton 是本项目内核。二者由配置选择，不自动切换。

RTN/SmoothQuant 的测试应与 W8A8 loader 测试分开解释：前者证明量化公式、fold 范围或数值对齐，后者才证明正式产物能被严格加载并走真实 INT8 GEMM。

```bash
uv run pytest tests/quantization/test_rtn_quant.py tests/quantization/test_smoothquant.py tests/quantization/test_quant.py -q
uv run pytest tests/quantization/test_w4a16_linear.py tests/kernels/test_marlin_gemm.py -q
```