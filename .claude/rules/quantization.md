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

三条路径不能混淆，文档与结论里必须写清是哪一条：

| 路径 | 产物 | `quantization` | 角色 |
| --- | --- | --- | --- |
| 真实引擎 W8A8-INT8 | llm-compressor 导出的 **compressed-tensors `int-quantized`** | `w8a8_int8` | 交付路径 |
| 真实引擎 W8A8-FP8 | llm-compressor `FP8_DYNAMIC` 导出的 **compressed-tensors `float-quantized`** | `w8a8_fp8` | 交付路径 |
| nano-native | `myvllm/quant/rtn.py`、`smoothquant.py`、`quantization="int8"` | `int8` | 数学 oracle 与对拍 |

`Config.__post_init__` 读 `config.json` 的 `quantization_config.format`，按
`myvllm/quant/scheme.py` 的 `FORMAT_TO_EXECUTION_PLAN` 判出唯一合法的 `quantization`；
显式传别的值直接报错。不要新增绕过这个判定的加载分支。

**INT8 与 FP8 是两份不同产物文件，不是同一份产物的两种读法。** 任何同时涉及两者的
benchmark、评测或报告必须分别给出各自的产物路径（如 `--w8a8` 与 `--fp8`），并把
`format` 记进结果 manifest（`benchmarks/protocol.py:artifact_lineage`）；缺产物时
显式报错或整行留空，不得用另一条血缘顶替后仍标成"FP8 vs INT8"。

`quantization="w8a8"` 是 `"w8a8_int8"` 的**输入别名**，`__post_init__` 就地规范化。
新代码写规范名；读到 `"w8a8"` 时不要假定它排除了 FP8——它只是历史拼写。

## 约束

- 离线量化统一由 llm-compressor 执行并保存 compressed-tensors 标准产物，
  不新增自研导出格式。产物 JSON 协议的事实源是 `myvllm/quant/artifact.py`。
- `lm_head` 不量化，这是现有全部 PPL/Recovery 结果的口径，改动会使历史数字失效。
- W8A8 dispatch profile 只决定融合与路由建议，**绝不触发运行期权重反量化**
  （`Config.w8a8_dispatch_profile` 的定义处注释）。`w8a8_dispatch_strict` 要求必须提供 profile。
- W4A16 只有固定的项目内 Triton 生产实现（`myvllm/layers/w4a16_triton.py`）；没有
  backend 开关或 fallback。Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除。
- `w8a8_dispatch_profile` / `w8a8_dispatch_strict` 只接受 `quantization="w8a8_int8"`；
  FP8 的选路由 `w8a8_fp8_gemm_backend` 承担，两套机制不通用。
- FP8 后端 A（`torch._scaled_mm`）的两条硬约束写在
  `operators/quant_fp8/pytorch/scaled_mm.py`：逐行/逐列缩放只在 `out_dtype=bfloat16`
  下数值正确（fp16 输出不报错但结果错），且 K、N 必须整除 16。两者都是显式
  `ValueError`，不得改成回退到另一后端——那是静默 fallback。
- `w8a8_fp8_gemm_backend="auto_probe"` 的磁盘缓存
  （`~/.cache/nano-vllm-opt/fp8_gemm_auto_probe.json`，`NANO_VLLM_FP8_AUTO_PROBE_CACHE`
  可覆盖）只决定"要不要重新花时间测"，选路结果永远来自真实测量：签名不匹配或文件
  损坏一律当 cache miss 重测。改点集或测量口径必须同步升 `FP8_AUTO_PROBE_VERSION`。
- `scripts/export_fp8_probe.py`（`FP8_DYNAMIC` 预设）导出的 FP8 产物**没有**
  `artifact_manifest.json`，因而没有版本三元组——现有 INT8 产物目录有。引用 FP8 的
  结果记 `format` + 路径，不要给 `write_result_document(artifact_path=...)`：
  那会因缺 manifest 直接报错。

## 精度结论纪律

- PPL / oracle 校验只反映权重反量化后的语言建模损失，**覆盖不到真实 INT8×INT8 kernel**。
  声称引擎路径无损必须走 `scripts/eval_recovery.py` 的真实引擎评测。
- 采样评测（如 `--limit 200`）不是完整社区分数，报告时必须标注样本量与置信区间量级。
- FP8 与 INT8 的 Recovery% 各自实测（`scripts/eval_recovery.py --fp8` 会在同一次运行里
  用同一份 FP16 分母跑出两列），不得由一条血缘的分数推断另一条：两者的权重量化
  粒度与数值格式都不同。
- 比较不同 checkpoint 的 SmoothQuant scale 时，逐层去除整体常数后再比，
  因为统一常数会被动态 A8 scale 与 W8 weight scale 抵消。
