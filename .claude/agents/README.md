# 角色化 session

`.claude/agents/*.md` 是两个 harness 共用的角色定义事实源：Claude Code 直接作为子代理
调用，pi 由 `.pi/bin/` 的启动脚本把同一份文件追加进系统提示词。文件里的 frontmatter
（`tools` / `model`）只对 Claude Code 生效，pi 侧的工具与写入边界由启动脚本执行。
注意 `.pi/` 被 `.gitignore` 排除：只有本目录随仓库分发，新 clone 里 `.pi/bin/` 的角色入口
需要本地重建。

| 角色 | 用途 | Claude Code | pi |
| ---- | ---- | ----------- | -- |
| `deep-reviewer` | M/L 实现完成后的独立审查，只报告不修改 | 子代理 | `.pi/bin/pi-review` |
| `fast-worker`   | 搜索、重命名、格式化等机械性收尾 | 子代理 | `.pi/bin/pi-fast` |

规矩：

- **审查与实现不同 session。** `deep-reviewer` 的检查清单同时是主 session 自审的清单。
- pi 侧 `pi-review` 由 bubblewrap 保证**当前仓库**只读：仓库内越权写拿到
  `EROFS`，缺 `bwrap` 直接拒绝启动。HOME、网络与仓库外路径仍有启动用户权限，这不是完整
  主机沙箱（细节见 `.pi/bin/_pi-readonly`）。
- `pi-fast` 可写且不自动建立 workspace；不得与实现 session 并发写同一 workspace。需要并行
  时先按 `rules/version-control.md` 显式建立独立 jj workspace。
- 模型由 `PI_REVIEW_MODEL` / `PI_FAST_MODEL` 指定；未设置时 `pi-review` 沿用 pi settings
  的解析结果，`pi-fast` 默认走高速档。
