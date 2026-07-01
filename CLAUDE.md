# nano-vllm-opt · Claude 开发指南

> 常驻加载只保留模型自己推不出来的项目专属事实与硬约束；通用工程常识不复述。
> 场景细则在 `.claude/rules/`，L 级流程在 `.claude/skills/ai-infra-workflow/`，
> 角色定义在 `.claude/agents/`，索引见本文末尾。本文件不复制它们，也不复制 spec 与
> `README.md` 里的需求与功能设计。

## 1. 定位与事实源

在 **RTX 4070 SUPER 12 GB** 上基于 nano-vLLM 打通 Qwen3-4B 的
**W8A8 量化 + INT8 分页 KV Cache + 融合 Triton 注意力 + 缓存管理与评测**链路。

冲突时按此顺序裁决：用户当前任务的明确要求 → 已确认的 feature spec
（`.superpowers/specs/`）→ 已复现的实验证据（`results/`）→ 当前代码、测试与配置
→ `README.md` 与 `openwiki/` → 外部文档与上游实现。

项目范围与架构导航由 **`openwiki/architecture/`** 承担：`overview.md` 是能力边界与归属总览，
`engine.md`、`kv-cache.md` 是子系统说明，`openwiki/quickstart.md` 是任务路由入口。它们继任了
已移出仓库的 `docs/project-design-report.md` 与 `docs/architecture.md`（`4208a70`），那两个文件
不得再被引用或用于裁决。openwiki 是 CI 从源码生成的派生层，与 `README.md` 同级排在末位：
用它导航和建立上下文，**不得**用它推翻代码、`results/` 或 spec；发现它与代码矛盾时以代码为准
并报告。生成意图与栏目约束的事实源是 `openwiki/INSTRUCTIONS.md`。

高层文档与代码不一致时，先指出差异，不得静默选一方。
`AGENTS.md` 是跨 harness 的最小启动层：只负责把 agent 路由到本文件、匹配规则与 skill，
不复制项目事实、设计或完整流程。项目事实、不变式与工作流仍以本文件为准；两者冲突时以
本文件为准。

## 2. 核心不变式

除非对应 spec 明确变更，以下是项目级硬约束；括号内是拥有细则的规则文件。

- 真实 W8A8 引擎路径只吃 **compressed-tensors** 产物，`myvllm/quant/` 的 RTN/SmoothQuant
  仅作数学 oracle 与对拍，两条血缘不得混淆（`quantization.md`）。
- 8-bit KV 是在线 **per-token-per-KV-head symmetric、scale-only**：signed `int8` payload
  与单个 FP32 缩放因子按同层同物理块索引绑定，没有零点，分配、共享、复用、回收全程同
  生命周期（`kv-cache.md`）。缩放因子取 FP32 是 FP8 档的硬要求，不是风格选择；该布局
  与退役的非对称 uint8 契约**逐字节等大**，不得对外叙述成显存收益。
- 新鲜 prefill 有意走原精度 KV；INT8 回读只覆盖 decode、prefix hit 与 chunked prefill。
  性能与质量结论必须写明适用路径。
- `kvcache_block_size` 默认 16，合法值须为 2 的幂且 `>= 16`——这是 Triton tile 对齐的硬
  约束，不是可任选的调度参数（`kv-cache.md`）。
- **不允许静默 fallback**：目标 kernel、量化格式或执行路径不可用时必须显式报错，或由
  `Config` 字段明确选择。
- 不得把 nano-vLLM 原有的前缀哈希、引用计数、空闲队列表述为本项目原创。
- 任何文档中未实测的占位数据不得猜测、外推或补写。

`myvllm/config.py` 的 `Config` 字段与 `__post_init__` 断言是执行路径的事实源
（`quantization` / `kvcache_dtype` / `kvcache_block_size` / `attention_backend` /
`kv_eviction_*` / `speculative*`）。新增开关必须同步在那里加断言，不得靠调用方自觉。
W4A16 没有 backend 开关：由 `quantization="w4a16"` 选路，实现固定是
`operators/w4a16/triton/`（`myvllm/layers/linear.py` 硬导入，且断言 `tp=1`）。

## 3. 仓库地图

| 路径                     | 职责                                                   |
| ------------------------ | ------------------------------------------------------ |
| `myvllm/engine/`         | 调度、block manager、KV backend/layout、驱逐、PD、投机 |
| `operators/`             | 全部算子实现事实源：attention、量化、GEMM、W4A16、KV cache store/dequant（多 backend 对照，见 `operators/__init__.py`） |
| `myvllm/quant/`          | compressed-tensors 加载、dispatch、RTN/SmoothQuant     |
| `myvllm/layers/`         | linear、attention、量化层、sampler 等模型组件          |
| `tests/`                 | 单元、边界、回归与集成验证                             |
| `benchmarks/`            | kernel 与端到端性能实验（`protocol.py` 定义结果协议）  |
| `scripts/`               | 量化产物导出与评测入口                                 |
| `configs/benchmarks/`    | 实验配置，禁止隐式默认切换路径                         |
| `results/`               | 真实运行后的方法、原始数据摘要与结论                   |
| `.superpowers/`      | `specs/` 为 feature spec，`plans/` 与 `logs/` 为历史归档 |
| `data/` `logs/`          | 评测数据与运行日志，默认视为生成物                     |
| `openwiki/`              | CI 生成；`architecture/` 是项目范围与架构入口，只读参考，改动落在源码或 `INSTRUCTIONS.md` |
| `.codegraph/`            | 代码索引，可用于导航，不作最终依据                     |

`coding-log.md` / `operations-log.md` 只在长任务、复杂调试、重要实验或用户要求时更新。

## 4. 环境与最小命令

```bash
uv sync --extra quant --extra dev            # 基础环境（含 pytest）；需要 lm-eval 时加 --extra eval
uv run python -m compileall -q myvllm        # 只改语法/导入时的最小静态检查
uv run pytest tests -q -m "not gpu"          # CPU-only 快回归
uv run pytest tests -q                       # 全量回归（GPU）
```

GPU 实验前确认 `.venv` 与依赖已同步。benchmark 与评测入口见 `benchmarks.md`，
测试运行方式与 marker 契约见 `tests.md`。`tests/conftest.py` 强制
`TORCH_COMPILE_DISABLE=1`，其 eager 舍入不等于生产路径。

## 5. 任务分级

个人 AI-infra demo，采用大厂纪律但不照搬重流程。

| 级别 | 适用                                                              | 流程                                                                   |
| ---- | ----------------------------------------------------------------- | ---------------------------------------------------------------------- |
| S    | 注释、文档修正、局部 bug、补单测、低风险配置                      | 读目标文件与其测试 → 说明预期 → 最小改动 → 跑最小验证 → 汇报           |
| M    | 单模块功能、量化加载、kernel 调参、benchmark 扩展、跨 2–4 文件     | 扫调用链与 1–2 个相似实现 → 简短计划与验收条件 → 小步实现 → correctness（必要时性能）→ review 与文档 |
| L    | KV 布局、scheduler/sequence 语义、CUDA graph 边界、量化格式、缓存生命周期、PagedEviction、公共接口、>5 子任务 | 见 `.claude/skills/ai-infra-workflow/`                                 |

S/M 的计划写在对话里即可，不必创建计划文件、spec 或 ADR。

## 6. 默认工作流

**研究**：先确认功能入口与调用链、相关 shape/dtype/device 与生命周期约束、现有测试与
benchmark 入口、最接近的既有实现。小改看 1 个近似模式即可，多种惯例并存时才扩到 2–3 个。

**计划**：写清修改文件、correctness oracle、验证命令、风险与停止条件；前提被推翻时先改
计划，不硬套原方案。

**实现**：沿用既有抽象、命名与数据布局；一次只改一个可验证假设；不删断言、异常检查或
数据完整性保护来换便利或性能。

**性能闭环**：先记固定条件下的 baseline，每次只试一个变更，依次 build/import → 独立
correctness → warmup 后稳态 profile。只有 correctness 通过且测量协议可信的结果才算数；
失败输出与负结果同样保留。速度数字不替代端到端、显存或质量证据。

**验证**：按风险由低到高，只跑与改动匹配的最小充分集合——
静态/导入 → CPU 单元测试 → kernel correctness → 模块集成 → 端到端生成 → 性能/显存/质量矩阵。
L 级或交付前才跑完整回归。

**Review**：实现后做一次反向审查，清单见 `.claude/agents/deep-reviewer.md`（主 session
自审与独立审查用同一份）。

**版本控制**：用 `jj`，禁止改写历史或暂存区的 Git 命令；动 VCS 前读
`.claude/rules/version-control.md`。已确认 spec 的实施默认保留其 jj 分层 change；计划
完成后仅建立一条从该计划基底出发、复制栈顶树的 Git-facing change，具体命令、等树验证
与发布授权边界以该规则的「已确认 spec：保留 jj 分层记录、向 Git main 发布单提交」为准。

## 7. 停止条件

出现以下情况先停下报告，不要继续扩大改动：

- 需求与已确认 spec、`results/` 既有结论或 `openwiki/` 描述的项目范围冲突；
- 需要改变核心不变式、公共格式或阶段范围；
- 同一问题连续 3 次修复或验证失败；
- 性能结果违反物理常识或超理论上限，怀疑测量失真；
- 必须扩到未计划的 scheduler、CUDA graph、block table 或 checkpoint 兼容改造；
- 缺少硬件、模型、数据或依赖，无法完成关键验证；
- 发现数据损坏或不可逆操作风险。

报告应含：已知事实、失败证据、最可能原因、下一步最小验证、需用户决定的取舍。

## 8. 完成定义与汇报格式

同时满足才算完成：实现与 spec/不变式一致；相关测试实际运行通过（或明确列出未运行项
及原因）；性能结论有可信 benchmark 而非代码推断；无 silent fallback 与未说明的行为
变化；文档与结果只更新必要部分且不超出证据；给出可复现命令。

编码任务默认按此汇报：**做了什么 → 改了哪里 → 如何验证（实际命令）→ 验证结果
→ 未验证与风险 → 文档与提交建议**。

禁止声称运行过未实际运行的命令，禁止用“应该没问题”代替证据。

## 9. 规则、技能与角色索引

`.claude/rules/*.md` 按 frontmatter 的 `paths:` 匹配加载，或按 `trigger:` 描述的场景主动
读取。**读写目标文件前先读完匹配的规则**，规则与需求冲突时指名规则并停下，不要悄悄满足
需求。

| 文件 | 何时读 |
| --- | --- |
| `rules/comments.md` | 写任何代码前——注释纪律、docstring 形式、张量布局标注 |
| `rules/cpp-cuda-comments.md` | 改 `operators/**/csrc/**` 的 C++/CUDA |
| `rules/kernels.md` | 改 Triton kernel、量化层与其数值测试 |
| `rules/kv-cache.md` | 改 KV 布局、block manager、驱逐、scheduler/sequence |
| `rules/quantization.md` | 改量化产物、加载、dispatch 与量化脚本 |
| `rules/benchmarks.md` | 改或运行 benchmark、写测量协议 |
| `rules/tests.md` | 改 `tests/**`——marker 契约、目录归类、共享设施 |
| `rules/docs-results.md` | 改 `docs/**`、`README.md`、`results/**` |
| `rules/version-control.md` | 任何 VCS 操作前 |
| `rules/tools.md` | 选择 MCP 或外部工具前 |
| `skills/ai-infra-workflow/` | L 级任务；已有有效 spec 或任务清单时不重复拆分 |
| `agents/README.md` | 需要独立审查、证据压缩或机械性收尾时的角色 session 用法 |

<!-- OPENWIKI:START -->

## OpenWiki

See [AGENTS.md](AGENTS.md) for OpenWiki agent instructions.

<!-- OPENWIKI:END -->
