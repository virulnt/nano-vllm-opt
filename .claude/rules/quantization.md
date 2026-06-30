---
paths:
  - "myvllm/quant/**/*.py"
  - "myvllm/utils/loader.py"
  - "myvllm/config.py"
  - "scripts/quantize_*.py"
  - "scripts/eval_*.py"
  - "tests/quantization/**/*.py"
  - "tests/distributed/test_tp_quant_equivalence.py"
---

# 量化产物与加载规则

## 血缘分离（最重要）

两条路径不能混淆，文档与结论里必须写清是哪一条：

| 路径 | 产物 | 角色 |
| --- | --- | --- |
| 真实引擎 W8A8 | llm-compressor 导出的 **compressed-tensors `int-quantized`** | 唯一交付路径 |
| nano-native | `myvllm/quant/rtn.py`、`smoothquant.py`、`quantization="int8"` | 数学 oracle 与对拍 |

`config.py:102-113` 会在检测到 `int-quantized` 产物时强制 `quantization="w8a8"`，
显式传别的值直接报错。不要新增绕过这个判定的加载分支。

## 约束

- 离线量化统一由 llm-compressor 执行并保存 compressed-tensors 标准产物，
  不新增自研导出格式。产物 JSON 协议的事实源是 `myvllm/quant/artifact.py`。
- `lm_head` 不量化，这是现有全部 PPL/Recovery 结果的口径，改动会使历史数字失效。
- W8A8 dispatch profile 只决定融合与路由建议，**绝不触发运行期权重反量化**
  （`config.py:53`）。`w8a8_dispatch_strict` 要求必须提供 profile。
- W4A16 唯一 backend 是项目内 `triton` 实现（`operators/w4a16/triton/`）；Marlin
  （HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除，不再是可选后端。

## 精度结论纪律

- PPL / oracle 校验只反映权重反量化后的语言建模损失，**覆盖不到真实 INT8×INT8 kernel**。
  声称引擎路径无损必须走 `scripts/eval_recovery.py` 的真实引擎评测。
- 采样评测（如 `--limit 200`）不是完整社区分数，报告时必须标注样本量与置信区间量级。
- 比较不同 checkpoint 的 SmoothQuant scale 时，逐层去除整体常数后再比，
  因为统一常数会被动态 A8 scale 与 W8 weight scale 抵消。
