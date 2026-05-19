# nano-vllm-opt — Agent Bootstrap

本文件是跨 harness 的**最小启动层**，不复制项目事实、设计或完整流程。项目级事实源、
不变式、任务分级、验证和汇报要求以 [`CLAUDE.md`](CLAUDE.md) 为准；冲突时服从它。

## 开始任务

1. 先读取 `CLAUDE.md`，再阅读目标文件和其调用链 / 测试。
2. 在读写目标前，加载 `.claude/rules/` 中路径匹配或场景触发的规则；若 harness 不会自动
   加载，必须显式读取。任何 VCS 操作前先读 `rules/version-control.md`。
3. L 级任务加载 `ai-infra-workflow` skill（Pi 已通过 `.pi/settings.json` 发现该 skill）；
   S/M 级不要套用重流程。已有有效 spec 或任务清单时直接继续，不重复规划。
4. 已确认 spec 的实施默认保留 jj 分层 change；计划完成时只建立一条从该计划基底复制栈顶
   树的 Git-facing change。精确流程、验证与发布授权边界见 `rules/version-control.md`，
   不对原栈 `squash`。
5. 以最小充分验证证明改动；只报告实际运行的命令和结果。性能、质量或兼容性结论必须有
   对应实测证据，不能由代码推断。

## Harness 边界

- 保持显式、可组合的工作流：不要自动扇出子任务或虚构 plan mode。
  需要独立审查、证据压缩或机械收尾时，按 `.claude/agents/README.md` 使用角色 session。
- `.pi/bin/pi-review` 与 `pi-bench` 用 bubblewrap 提供只读边界；没有 `bwrap` 时应失败，
  不得降级为仅提示词约束。
- 外部研究先本地搜代码；确有未知点时按 `rules/tools.md` 使用官方文档或 Exa 的渐进检索。
  保留来源、版本 / commit 与适用边界；无证据时写“未知”。

## OpenWiki

`openwiki/` 是 CI 生成的导航与说明层，不是设计或实验事实源。不要手改生成页面；改源码、
测试、`results/` 或 `openwiki/INSTRUCTIONS.md`，再让 workflow 生成。代码、测试、已复现实验
和确认 spec 与 Wiki 冲突时，按 `CLAUDE.md` 的事实源顺序裁决并报告差异。

<!-- OPENWIKI:START -->

## OpenWiki

This repository has a generated `openwiki/` evidence index. It is optional just-in-time context, not required startup reading.

- Treat source code and tests as authoritative. A brief's unknowns and review items are verification gaps, not automatic requirements.
- Prefer the narrowest quiet validation that proves the changed behavior. Preserve complete failure output.

The scheduled OpenWiki GitHub Actions workflow refreshes the repository wiki. Do not hand-edit generated OpenWiki pages unless explicitly asked; prefer updating source code/docs and letting OpenWiki regenerate.

<!-- OPENWIKI:END -->
