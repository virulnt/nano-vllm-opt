# 版本控制（Jujutsu）

本规则无 `paths:`，Claude Code 常驻加载；其他 harness 执行任何 jj/git 命令前须显式读取。

本检出以 `jj` 为主 VCS，Git 只作底层兼容层与 GitHub transport。开始工作前跑 `jj status`、
`jj diff --summary` 与必要的 `jj log`，以 jj 的 working-copy change 和 DAG 为准；`jj status`
显示的 changes 不等于 Git index 里有未提交内容。

## 提交说明

新建或改写的提交说明一律用“标题、空行、项目符号”格式：

```text
<type>(<scope>): <简明中文摘要>

- <已实现的能力或行为变化>
- <已实现的能力或行为变化>
- <验证结果或兼容性边界>
```

- `scope` 仅在能准确说明子系统时使用；正文只陈述已验证的事实。
- 不得包含 `Co-Authored-By`、`Claude-Session`，以及任何 Claude / AI 协作署名、模型标识或
  会话链接；新建、改写描述后与发布前各人工确认一次。

## 命令边界

- 常用只读与安全写：`jj status`、`jj diff`、`jj log`、`jj new`、`jj describe`。用 `jj new`
  建自己的 child change，不把新工作混进用户或其他 Agent 的 change。
- **禁止改写历史或暂存区的 Git 命令**：`git add`、`git commit`、`git reset`、
  `git checkout` / `git switch`、`git rebase`、`git merge`、`git clean`、`git push`；Git 只做
  必要的只读兼容检查。
- **未经当前任务明确要求，禁止** `jj squash`、`jj split`、`jj rebase`、`jj abandon`、
  `jj bookmark` 写操作与 `jj git push`：它们重写 DAG、删除 change、移动 publication ref 或
  触发外部写入。
- 一个 Agent 只操作自己的 workspace 与 change stack；当前 `@` 含来源不明的修改时先报告，
  或 `jj new` 后再开始。多 Agent 并行时各建 workspace（如
  `jj workspace add ../nano-vllm-opt-claude --name claude`），不同时 rewrite 同一个 change。

## 发布到 Git main

已确认计划（本地 `.superpowers/plans/`）的发布：保留 jj 分层 change，另建平行的 Git-facing
单提交再推送，**不对原栈 `jj squash`**。执行前加载 `jj-publish-spec` skill，不凭记忆操作。
