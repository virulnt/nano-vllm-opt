# 角色化 session

`.claude/agents/*.md` 是两个 harness 共用的角色定义事实源：Claude Code 直接作为子代理
调用，pi 由 `.pi/bin/` 的启动脚本把同一份文件追加进系统提示词。文件里的 frontmatter
（`tools` / `model`）只对 Claude Code 生效，pi 侧的工具与写入边界由启动脚本执行。

| 角色 | 用途 | Claude Code | pi |
| ---- | ---- | ----------- | -- |
| `deep-reviewer` | M/L 实现完成后的独立审查，只报告不修改 | 子代理 | `.pi/bin/pi-review` |
| `bench-reader`  | 压缩 `results/`、`logs/` 与 profiler 输出为证据摘要 | 子代理 | `.pi/bin/pi-bench` |
| `fast-worker`   | 搜索、重命名、格式化等机械性收尾 | 子代理 | `.pi/bin/pi-fast` |

规矩：

- **审查与实现不同 session。** `deep-reviewer` 的检查清单同时是主 session 自审的清单。
- pi 侧 `pi-review` / `pi-bench` 的只读性由 bubblewrap 挂载保证，不由提示词保证：越权写
  拿到 `EROFS`，缺 `bwrap` 直接拒绝启动（细节见 `.pi/bin/_pi-readonly`）。
- 模型由 `PI_REVIEW_MODEL` / `PI_BENCH_MODEL` / `PI_FAST_MODEL` 指定；未设置时
  `pi-review` / `pi-bench` 沿用 pi settings 的解析结果，`pi-fast` 默认走高速档。
