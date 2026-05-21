# 项目工作流路由

Pi 启动时按优先级加载仓库根 `AGENTS.md`；该文件要求任务开始后先读取 `CLAUDE.md`。不得
假定两者会由 Pi 同时自动注入。遇到已确认 `.superpowers/specs/` 的实施计划或任何 VCS 操作
时，必须读取并遵守 `.claude/rules/version-control.md`；该文件是 jj 分层、Git-facing 单提交、
等树验证、提交说明检查与发布授权边界的唯一详细事实源。不得在本文件复制或改写该流程。
