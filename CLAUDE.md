# nano-vllm-opt · Claude 开发指南

## 1. 定位与事实源

本项目在 RTX 4070 SUPER 12 GB 上实现 Qwen3-4B 的 compressed-tensors W8A8、
scale-only INT8/FP8 分页 KV Cache、融合 attention 与缓存管理。

冲突时按此顺序裁决：用户当前任务 → 已确认 feature spec（`.superpowers/specs/`）→ 当前代码、
测试与配置 → [`docs/optimization-report.md`](docs/optimization-report.md) 的实测摘要 → README、
`openwiki/` 与外部文档。历史 spec 是设计记录，不替代当前实现；报告中的数字只代表其声明的
硬件、版本与 workload，不外推为当前性能。`openwiki/` 为保留的只读生成资料，不手改页面；它是
按需查阅的补充索引，不是启动必读，其中的 unknowns 与 review 项不自动构成需求。

## 2. 核心不变式

- 真实 W8A8 引擎路径只接受 compressed-tensors 产物；`myvllm/quant/` 的 RTN/
  SmoothQuant 只作数学 oracle 与对拍。
- INT8/FP8 KV 采用在线 per-token-per-KV-head、scale-only 存储：payload 分别为
  `torch.int8` / `torch.float8_e4m3fn`，每个 payload 对应一个 FP32 scale，无零点；
  payload 与 scale 的分配、共享、复用和回收生命周期一致。
- 新鲜 prefill 使用原精度 KV；INT8/FP8 回读只覆盖 decode、prefix hit 与 chunked prefill。
- `kvcache_block_size` 默认 16，必须为不小于 16 的 2 次幂。
- 不允许 silent fallback：目标 kernel、量化格式或执行路径不可用时必须显式报错，
  或由 `Config` 字段明确选择。

`myvllm/config.py` 的 `Config` 字段和 `__post_init__` 断言是执行路径的事实源。新增开关
必须在那里同步定义和校验。

## 3. 仓库地图

| 路径 | 职责 |
| --- | --- |
| `myvllm/engine/` | 调度、block manager、KV backend/layout、驱逐、PD、投机 |
| `operators/` | attention、量化、GEMM、KV cache 算子实现与独立 oracle |
| `myvllm/quant/` | compressed-tensors 加载、dispatch、RTN/SmoothQuant oracle |
| `myvllm/layers/` | linear、attention、量化层、sampler 等模型组件 |
| `tests/` | 单元、边界、回归与集成验证 |
| `docs/optimization-report.md` | 项目实测摘要、结论边界与证据说明 |
| `docs/*.excalidraw` | 架构与关键优化链路图 |
| `openwiki/` | 保留的生成文档，只读 |
| `.superpowers/specs/` | 已确认 feature spec 与历史设计记录 |
| `data/`、`logs/` | 本地生成物，不入库 |

## 4. 环境与验证

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

`tests/conftest.py` 强制 `TORCH_COMPILE_DISABLE=1`；其 eager 舍入不等于生产路径。

## 5. 任务分级

| 级别 | 适用 | 流程 |
| --- | --- | --- |
| S | 注释、文档、局部 bug、低风险配置 | 读目标与测试 → 最小改动 → 最小验证 |
| M | 单模块功能或跨 2–4 文件改动 | 扫调用链 → 简短计划与验收条件 → 实现与验证 |
| L | KV 布局、scheduler/sequence、CUDA graph、量化格式、缓存生命周期、公共接口或有明确依赖链的大改动 | 见 `.claude/skills/ai-infra-workflow/` |

## 6. 默认工作流

先确认入口、调用链、shape/dtype/device、生命周期约束和相关测试；沿用既有抽象，
不删断言、异常检查或数据完整性保护来换便利。按静态/导入、目标测试、子系统测试、
端到端路径的风险顺序验证。完成后按 `.claude/agents/deep-reviewer.md` 反向自审。

## 7. 停止条件

需求与已确认 spec 冲突、需要改变核心不变式或公共格式、连续三次验证失败、或范围扩展到
未计划的 scheduler/CUDA graph/block table/兼容性改造时，先报告而不是继续扩大改动。

## 8. 汇报

汇报“做了什么 → 改了哪里 → 实际验证命令与结果 → 未验证与风险”。不得声称运行过未执行的
命令；性能、质量和兼容性结论必须有实测证据。

## 9. 规则索引

| 文件 | 何时读 |
| --- | --- |
| `rules/comments.md` | 写代码前 |
| `rules/cpp-cuda-comments.md` | 改 C++/CUDA |
| `rules/kernels.md` | 改 Triton kernel、量化层或数值测试 |
| `rules/kv-cache.md` | 改 KV 布局、block manager、驱逐、scheduler/sequence |
| `rules/quantization.md` | 改量化产物、加载或 dispatch |
| `rules/tests.md` | 改 `tests/**` |
| `rules/version-control.md` | 任何 VCS 操作前 |
| `rules/tools.md` | 选择 MCP 或外部工具前 |

带 `paths:` 的规则由 Claude Code 在读写匹配文件时自动注入；`tools.md` 与
`version-control.md` 无 `paths:`，常驻加载。pi 没有 rules 机制，需按 `AGENTS.md` 显式读取。
`AGENTS.md` 是 pi / Codex 的入口，Claude Code 不会自动加载它；两者的共同事实源是本文件。

<!-- OPENWIKI:START -->

## OpenWiki

See [AGENTS.md](AGENTS.md) for OpenWiki agent instructions.

<!-- OPENWIKI:END -->
