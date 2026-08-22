---
type: 量化参考路径
title: 在线 INT8 与量化数学参考
description: 区分在线 INT8 对照路径、RTN/SmoothQuant 数学参考实现与 compressed-tensors 正式 W8A8 的生产边界，并记录当前不存在 W4A16/Marlin 执行面。
tags: [quantization, int8, oracle]
openwiki:
  roles: [domain, testing]
  change_kinds: [quantization, correctness]
  source_paths: [myvllm/layers/linear.py, myvllm/quant/rtn.py, myvllm/quant/smoothquant.py]
  symbols: [LinearBase, quant_per_channel, quant_per_token]
  test_paths: [tests/quantization/test_rtn_quant.py, tests/quantization/test_smoothquant.py]
  invariants: [RTN 与 SmoothQuant 仅作数学参考，不是正式 W8A8 工件血缘。, 当前工作树不存在 W4A16 或 Marlin 的实现、配置和测试面。]
  validation_commands: [uv run pytest tests/quantization/test_rtn_quant.py tests/quantization/test_smoothquant.py -q]
---

# 在线 INT8 与量化数学参考

这些路径与[正式 W8A8](w8a8.md)并存，但职责不同。任何改动都不得把它们表述为 compressed-tensors W8A8 的生产来源、兼容替代或 silent fallback；正式 loader、工件格式与真实 consumer 的边界由[正式 W8A8](w8a8.md)单独定义。

| 模式或模块 | 当前行为 | 边界 |
|---|---|---|
| `quantization="int8"` | 加载浮点 Linear 后由 `quant_per_channel` 在线生成 INT8 权重；每次 Linear 输入由 `quant_per_token` 动态量化为 A8 | 对照路径；没有 compressed-tensors 的 schema、header 或 manifest 血缘 |
| `myvllm/quant/rtn.py` | RTN 量化与反量化公式 | 数学 oracle，不进入真实 W8A8 引擎血缘 |
| `myvllm/quant/smoothquant.py` | 收集激活、计算 scale、fold RMSNorm/Linear | 校准和数学对拍，不是生产 loader 或执行路径 |

`myvllm/layers/linear.py` 的 `_EXECUTION_PLAN_BY_QUANT_MODE` 仍将在线 `int8` 映射到 INT8 GEMM 方案，因此它可能复用部分 Linear/GEMM 数学契约；这不改变其权重来源是运行时在线量化的事实。若改动该映射，必须同时验证 `LinearBase` 的 dtype、scale ABI 和调用方模式设置，避免把在线路径误认证为离线工件。

## 当前没有 W4A16/Marlin 路径

当前 `myvllm/` 与 `operators/` 文件树没有 `w4a16` 名称的实现或 kernel，`Config` 没有 `w4a16_backend`，`pyproject.toml` 也没有 `marlin` extra；对应的 W4A16 测试文件同样不存在。故不能记录任何 W4A16 packed layout、Triton import、TP 约束或 Marlin fallback 为当前行为。若未来重新引入，需同时建立实际 consumer、明确 Config 选择面、包内导出、数学 oracle、kernel 测试和模型接线测试；只有定义模块或单一 kernel 通过不足以构成交付面。算子分层与显式失败语义见[算子子系统](../operators/overview.md)。

## 变更与验证

RTN/SmoothQuant 测试只证明量化公式、fold 范围或数值对齐；它们不能替代 compressed-tensors loader、GEMM 后端解析或真实模型消费者的验证。修改数学参考时从 `rtn.py`、`smoothquant.py` 及其同名测试开始；修改正式量化时改走[正式 W8A8 的变更配方](w8a8.md)。

```bash
uv run pytest tests/quantization/test_rtn_quant.py tests/quantization/test_smoothquant.py -q
```
