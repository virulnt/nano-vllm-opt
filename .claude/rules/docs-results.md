---
paths:
  - "results/**/*.md"
  - ".superpowers/**/*.md"
  - "README.md"
  - "coding-log.md"
  - "operations-log.md"
---

# 文档与结果规则

## 层级与单一事实源

| 文件 | 承担 | 更新时机 |
| --- | --- | --- |
| `README.md` | 项目主旨、核心贡献、硬件/模型、最小命令与可验证结果 | 对外接口或结论变化时 |
| `.superpowers/specs/` | 功能设计、接口、数据流、验收、非目标 | L 级必须，M 级按需 |
| `.superpowers/plans/` `logs/` | 历史执行计划与操作日志 | 归档性质，不作现状依据 |
| `results/` | 真实实验方法、环境、原始数据摘要、失败格、结论 | **只有真实运行后** |
| `openwiki/architecture/` | 项目范围、能力边界与子系统架构（继任已删除的设计报告与架构文档） | 由 workflow 从源码生成；只改 `INSTRUCTIONS.md`，不手工编辑生成页 |
| `openwiki/` 其余栏目 | 量化、算子、引擎、profiling 的导航与说明 | 同上 |
| `CLAUDE.md` 与 `.claude/` | Agent 行为与工程纪律 | 不复制 feature spec |

`superpowers/` 已从 `docs/` 下移到仓库根的 `.superpowers/`（`.gitignore` 内），`docs/` 目录
本身已不存在。`docs/project-design-report.md`、`docs/architecture.md`、`docs/rfcs/`、`docs/decisions/`、
`docs/findings/`、`docs/quantization/` 已在 `4208a70` 移出版本控制：项目范围与架构导航改由
`openwiki/architecture/` 承担（见 `openwiki/INSTRUCTIONS.md` 第 4 条与
`openwiki/architecture/overview.md` 开头的裁决声明），其余栏目没有继任者。下面的 RFC
与 ADR 约定是**新建这类文档时**的格式要求，不表示它们当前存在，引用前先确认。

对 openwiki 的写作要求（中文不夹散落英文、shape/dtype/生命周期与代码一致、微基准不得外推
为端到端收益、performance claim 必须关联 `results/`）由 `openwiki/INSTRUCTIONS.md` 定义；
要改 wiki 的口径就改那份文件，再由 workflow 重新生成。

需要记录不可逆、跨模块或未来代价高的技术决策时，新建 `docs/decisions/`，
不要为普通实现细节创建 ADR。

引用上层或专项文档，不跨文档复制大段内容。

## results/ 的硬约束

- 没有实际运行不得更新任何数值，禁止外推、估算或"参照上次"。
- 每份结果必须写清：环境（GPU/CUDA/Torch/Triton/commit）、执行路径
  （W8A8 还是 FP16、INT8 KV 还是 FP16 KV、eager 还是 CUDA graph）、样本量、复现命令。
- 保留失败格与 OOM 证据，不允许只展示成功样本。
- 不同批次的数字不可直接拼表；组间不可比时要显式写出，只保证组内相对比较有效。
- 结论不得超出证据范围：采样评测标注样本量，未测路径写"未覆盖"。

## 语言与风格

项目文档默认简体中文，标识符与标准术语保留英文。注释与文档解释"为什么"和硬约束，
不复述代码，也不写"本次修改了 X"式的变更说明——那是版本控制的职责。

`coding-log.md` / `operations-log.md` 只在长任务、复杂调试、重要实验或用户明确要求时
更新，避免制造无价值流水账。

## 求职项目文档组合与 RFC

真要重建这套求职文档时，采用“项目展示 + 总体架构 + 核心 RFC + Benchmark 方法 + ADR”的
组合结构，参考 Alibaba OpenSandbox OSEP 的完整工程章节与 ByteDance UI-TARS RFC 的简洁
表达，只吸收适合个人 AI-infra 项目的部分，不复制大公司的审批角色和会议流程。
`.superpowers/specs/` 是实施期 feature spec，RFC 是稳定后的设计契约，二者不互相复制；
架构文档是求职者友好的入口，不承担项目范围裁决。

### 各文档写作要点

- **README**：一分钟讲清问题、三项核心贡献、硬件/模型、最小命令和可验证结果；
  不堆实现细节，不展示无法从 `results/` 追溯的数字。
- **Architecture**：五到十分钟讲清组件、控制流/数据流、量化表示、KV 生命周期、
  关键不变式、模块地图和设计文档导航。
- **RFC**：只用于核心优化、跨模块语义、公共接口或高风险性能路径；小修复和普通注释
  不建 RFC。
- **Benchmark method**：定义环境、baseline、warmup、repeat、同步、统计量、矩阵、
  manifest 和停止条件；不手工保存结果数字。
- **ADR**：记录一个已经作出的长期决策及代价，例如选用某种 artifact/layout/backend；
  普通实现细节、实验过程和未决定方案不建 ADR。

### RFC 组合模板

核心 RFC 默认包含以下章节；不适用的章节写明“不适用”及原因，不静默删除：

1. 元数据：状态、创建/更新日期、关联 issue/spec；
2. Summary 与 Basic example；
3. Motivation、Goals、Non-Goals；
4. Requirements 与可验收标准；
5. Proposal、约束、风险与缓解；
6. Detailed design：接口、tensor/layout、数据流、生命周期、错误处理、兼容性；
7. Test plan 与 Benchmark plan：correctness oracle、矩阵、环境和复现命令；
8. Drawbacks、Alternatives（包括维持现状）；
9. Adoption / Upgrade / Migration / Rollback；
10. How we teach this：README、架构图、示例和面试讲解需要更新什么；
11. Unresolved questions：未实测假设、未决边界和长期维护风险。

### 求职项目表达要求

- 原创性边界见 `CLAUDE.md`「核心不变式」，文档表达不得与之矛盾；
- 每项贡献按“问题 → 约束 → 方案 → trade-off → 证据 → 未覆盖”闭环；
- 架构图只画对理解关键的数据流、控制流和生命周期，图中名称能映射到真实代码；
- 设计文档不复制大段代码，使用稳定符号/文件链接和最小伪代码；
- 性能结论必须链接 `results/`，面试文档可以提炼讲法但不能成为事实源。
