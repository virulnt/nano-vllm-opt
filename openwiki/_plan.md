---
type: 文档更新计划
title: 当前变更影响与文档处置计划
description: 对 7561f145 之后当前工作树的受影响系统、跨系统关系、证据与目标页面进行映射；Git shell 受 .openwikiignore 限制，使用 HEAD reflog 与当前源码、测试核验。
tags: [planning, maintenance, impact-analysis]
openwiki:
  roles: [repository]
  change_kinds: [documentation-update]
  source_paths: [.git/HEAD, .git/logs/HEAD]
---

# 当前变更影响与文档处置计划

## 基线与发现方式

- 上次记录：`7561f1451251cdaa4c54cc8e29148e52499b64b0`。
- 当前 `.git/HEAD`：`c64bcdb9a5235041a5d1e65dee8ccd5af62ad431`。
- `git` shell 命令被激活的 `.openwikiignore` 策略拒绝；不得绕过。依据 `.git/logs/HEAD` 可确认基线之后存在一系列 jj export，影响面改由当前源码、测试、manifest、README、results 与现有 wiki 的定向比对确定。

## 受影响系统清单

| 优先级 | 组件或工作流 | 目标页面/章节 | 主要证据 | 处置 |
|---|---|---|---|---|
| 高 | operators 注册、平级 backend 与具体 kernel | `operators/overview.md` | `operators/__init__.py`、各算子族 `__init__.py`、`tests/kernels/` | 待核验；发现不一致则更新 |
| 高 | W4A16 实现位置与交付边界 | `operators/overview.md`、`quantization/other-paths.md`、`architecture/overview.md`、`quickstart.md` | `operators/w4a16/`、`myvllm/layers/linear.py`、`pyproject.toml`、W4A16 测试 | 待核验；重点确认是否已迁入 operators |
| 高 | INT8/FP8 分页 KV 的 CUDA 写入、prefill、decode | `architecture/kv-cache.md`、`operators/overview.md` | `myvllm/engine/kv_backend.py`、`operators/kv_cache/`、`operators/mini_flash_attention/`、对应测试 | 待核验；维持 correctness-first 边界 |
| 高 | 性能归因与结果协议 | `profiling/benchmarks.md`、`profiling/evaluation.md` | `benchmarks/`、`results/`、`tests/benchmarks/`、`tests/evals/` | 待核验；不得从微基准外推 |
| 中 | 引擎调度、block manager、驱逐 | `architecture/engine.md`、`architecture/kv-cache.md` | `myvllm/engine/`、`tests/engine/` | 若契约未变则已覆盖 |
| 中 | compressed-tensors W8A8 dispatch 与 Linear | `quantization/w8a8.md`、`model/layers.md` | `myvllm/quant/`、`myvllm/layers/`、`tests/quantization/` | 若契约未变则已覆盖 |
| 中 | 异步、PD、投机 | `engine/async.md`、`engine/pd.md`、`engine/speculative.md` | 对应 engine 文件与测试 | 若无新接线则已覆盖 |
| 低 | 移除的旧 docs 与生成目录 | 无 | 当前树与 brief | out of scope；不得引用或推断 |

## 关系设计

- `Config/模型层` -> 显式选择并调用 -> `operators backend`。
- `KVCacheBackend` -> 将 payload、FP32 scale 与 block table 交给 -> `分页 attention consumer`。
- `compressed-tensors 工件检查` -> 决定执行方案并接线 -> `Linear/GEMM`。
- `算子微基准` -> 提供局部归因但必须经 -> `引擎测量` -> 再由 -> `端到端确认`。
- `质量门禁` -> 约束性能结论有效性并区分 -> `fresh 与 chunked KV 消费路径`。

## 草拟后复核

待完成定向源码核验后补记实际编辑与未覆盖的一跳依赖。