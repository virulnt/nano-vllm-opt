---
name: ai-infra-workflow
description: >
  nano-vllm-opt 的 L 级高风险变更工作流。仅用于 KV layout / block table /
  scheduler 状态机 / CUDA graph 边界 / 量化工件协议 / cache 生命周期 /
  PagedEviction / 公共接口等跨模块语义变更，或具有明确依赖链的大型改动。
  已有有效 spec / task plan 时直接继续执行，禁止重复规划。S/M 级任务不要调用。
---

# L 级任务工作流

目标是把高风险系统改动收敛为：

**明确契约 → 最小爆炸半径 → 分步实现 → 独立验证 → 可复现证据**。

这不是强制的 plan mode，也不要求自动拆子任务；只在风险和依赖关系确实需要时增加状态与并行。

## 1. 判级与 Fast Path

命中任一条即按 L 级处理：KV layout、slot mapping、block table、scheduler / sequence
状态机、CUDA graph 边界、量化工件或 loader contract、cache 生命周期 / 引用计数 /
prefix reuse / PagedEviction、跨模块公共接口或持久化格式，或者跨模块且有超过 5 个有
依赖关系的实现任务。文件多或改动行数多本身不构成 L 级。

先检查 `.superpowers/specs/`、已有 acceptance criteria、任务依赖清单和当前任务是否只是
已有计划的一步。若已有仍适用的设计，引用它的章节、补齐过期假设后直接执行；不要重写
相同的 spec 或重新拆分同一任务。

## 2. 先固定可证伪的契约

在改代码前写出以下最小集合；单 session 可留在对话，跨 session 才写
`.pi/work/<task>.md`：

- 目标行为、非目标和不可改变的不变式；
- 入口、调用链、数据 shape / dtype / layout、所有权和生命周期；
- 受影响模块及其依赖顺序，明确哪些边界不改；
- 独立 correctness oracle、覆盖矩阵、最小验证命令；
- 性能假设、固定 baseline、测量协议和停止条件（若涉及性能）。

优先从代码、测试、已复现实验和已确认 spec 取证；查外部资料只为补一个明确未知点。
外部检索先读 Exa / 搜索结果的相关摘要或官方 API 文档，只有摘要不足以裁决时再取全文；
记录 URL、版本或 commit 与适用边界，不把检索摘要当作实验结论。

## 3. 最小实现顺序

1. 先建立或更新能失败的测试 / oracle，尤其是错误路径和边界输入；
2. 从最底层的 layout、格式或纯函数开始，小步修改并立即验证；
3. 再接入存储、调度、kernel dispatch 和公共接口；
4. 每步检查 Config 断言、显式错误语义、资源回收和邻近注释；
5. 最后才更新真实运行后才可写的 `results/` 或对外结论。

一次只验证一个假设。不得为了临时打通而删除断言、降级 dtype / backend、跳过测试或引入
silent fallback。前提被推翻时先更新契约和计划，再继续实现。

## 4. 验证与证据

按风险递增运行：静态 / 导入 → 针对性 CPU 测试 → 独立 kernel oracle → 子系统集成 →
真实模型端到端 → benchmark、显存和质量矩阵。KV 生命周期变更按
`.claude/rules/kv-cache.md` 列出的整组回归执行；性能变更必须先有同条件 baseline，并按
`.claude/rules/benchmarks.md` 保留 manifest、失败格和分布统计。

每项结果记录实际命令、环境、输入配置、通过 / 失败输出和未覆盖项。没有证据时写“未验证”
或“未知”，不以代码推断补成性能、质量或兼容性结论。失败三次、测量违反物理常识、或爆炸
半径越过已写边界时，按 `CLAUDE.md` 的停止条件报告而不是继续扩张。

## 5. 审查、分工与恢复

实现完成后用 `deep-reviewer` 清单做反向自审；需要独立视角时另开 session，使用
`.pi/bin/pi-review` 的只读入口或 Claude Code 的 `deep-reviewer` 角色。大量日志或 profiler
输出可交给 `bench-reader`，其返回只应包含结构化观测、缺失项和下一步采集需求；结论仍由
主 session 结合 correctness 与完整证据作出。

不要为仪式自动扇出子任务。只有任务互不写同一工作区、输入与验收格式明确、且合并成本低时
才并行；每个角色只返回其最小、可引用的结果，避免把中间推理和原始大输出塞回主上下文。
跨 session 恢复时从 `.pi/work/` 的当前事实、已运行命令和未决假设继续；任务结束后把确认的
设计提升到 spec、实测数据提升到 `results/`，再删除草稿。

## 6. 完成门槛

完成前确认：实现符合不变式和已确认 spec；相关验证实际通过或已明确未运行原因；不存在
silent fallback；性能结论来自可信测量；文档没有超出证据；审查问题已修复或明确记录。汇报
“改动 → 证据（实际命令）→ 结果 → 未验证 / 风险 → 后续建议”，不声称运行过未执行的命令。
