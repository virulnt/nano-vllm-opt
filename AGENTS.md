# nano-vllm-opt — Agent Bootstrap

项目事实、设计和流程以 [`CLAUDE.md`](CLAUDE.md) 为准；冲突时服从它。

## 开始任务

1. 先读取 `CLAUDE.md`，再阅读目标文件、调用链和相关测试。
2. 读写前加载 `.claude/rules/` 中路径匹配的规则；任何 VCS 操作前读取
   `rules/version-control.md`。
3. 触及 KV layout、scheduler、CUDA graph、量化产物协议、缓存生命周期或跨模块公共接口时，
   加载 `ai-infra-workflow` skill；已有有效 spec 时直接继续，不重复规划。
4. 以最小充分验证证明改动；只报告实际运行的命令和结果。

## 边界

- 不自动扇出子任务；需要独立审查时按 `.claude/agents/README.md` 使用角色 session。
- 外部研究先搜本地代码；确有未知点时按 `rules/tools.md` 使用官方文档或 Exa。
- `results/` 与 `openwiki/` 是保留的只读历史资料，不手改生成页面；`data/`、`logs/`、缓存与 IDE
  文件是本地生成物，不是版本化事实源。

<!-- OPENWIKI:START -->

## OpenWiki

This repository has a generated `openwiki/` evidence index. It is optional just-in-time context, not required startup reading.

- Treat source code and tests as authoritative. A brief's unknowns and review items are verification gaps, not automatic requirements.
- Prefer the narrowest quiet validation that proves the changed behavior. Preserve complete failure output.

The scheduled OpenWiki GitHub Actions workflow refreshes the repository wiki. Do not hand-edit generated OpenWiki pages unless explicitly asked; prefer updating source code/docs and letting OpenWiki regenerate.

<!-- OPENWIKI:END -->
