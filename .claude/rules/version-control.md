# 版本控制（Jujutsu）

本规则不带 `paths:`，由 Claude Code 常驻加载；其他 harness 在查看工作状态、准备提交建议、
管理 workspace 或执行任何 jj/git 命令前必须显式读取。

本检出用 Jujutsu（`jj`）作为主 VCS 接口；Git 只作底层兼容层与 GitHub transport。
开始工作前先跑 `jj status`、`jj diff --summary` 与必要的 `jj log`，以 `jj` 的
working-copy change 和 DAG 为准，不以 Git index 判断工作状态。

## 提交说明

所有新建或改写的提交说明均使用“标题、空行、项目符号”的格式：

```text
<type>(<scope>): <简明中文摘要>

- <已实现的能力或行为变化>
- <已实现的能力或行为变化>
- <验证结果或兼容性边界>
```

- `scope` 仅在能准确说明子系统时使用；正文只陈述已验证的事实。
- 不得包含 `Co-Authored-By`、`Claude-Session`，以及任何 Claude / AI 协作署名、模型标识或会话链接。
- 新建或改写描述后，人工确认标题、正文项目符号与禁用署名要求；发布前再检查一次。

- 常用只读与安全写：`jj status`、`jj diff`、`jj log`、`jj new`、`jj describe`。需要明确的
  logical change 边界时用 `jj new` 建自己的 child change，避免把新工作混进用户或其他
  Agent 的 change。
- **禁止改写历史或暂存区的 Git 命令**：`git add`、`git commit`、`git reset`、
  `git checkout` / `git switch`、`git rebase`、`git merge`、`git clean`、`git push`。
  只有必要的兼容性只读检查才用 Git，且优先仍用 `jj`。
- **未经用户当前任务明确要求，禁止** `jj squash`、`jj split`、`jj rebase`、`jj abandon`、
  `jj bookmark` 的写操作与 `jj git push`。它们重写 DAG、删除 change、移动 publication ref
  或触发外部写入，必须由用户 review 后决定。
- 一个 Agent 只操作自己的 workspace 与自己的 change stack。不改写、整理或续编其他
  workspace 的 working-copy change；发现当前 `@` 含来源不明的修改时先报告，或 `jj new`
  建 child change 后再开始。
- 多 Agent 并行时各建独立 workspace，例如
  `jj workspace add ../nano-vllm-opt-pi --name pi`、
  `jj workspace add ../nano-vllm-opt-claude --name claude`。禁止两个 Agent 同时 rewrite
  同一个 change，避免 divergent changes。

## 已确认 spec：发布到 Git main

对已确认实施计划（本地 `.superpowers/plans/`）的发布，默认保留计划内的 jj 分层 change，另建一条
平行的 Git-facing 单提交再推送；**不对原栈执行 `jj squash`**，它会移动变更并废弃原
source change。完整的六步流程（base/top 固定为具体 commit ID、`jj restore` 复制树内容、
等树验证、`main@origin == <base>` 前置检查、临时 bookmark 清理）见 `jj-publish-spec` skill，
执行前加载它，不要凭记忆操作。

`jj status` 会把当前 working-copy change 显示为 changes；这不等于 Git index 中存在未
提交内容。

agent 配置分两类，改动前先确认属于哪一类。`CLAUDE.md` 与 `.claude/`（`rules/`、`agents/`、
`skills/`）纳入版本控制，改动会出现在 `jj status`。`AGENTS.md` 与整个 `.pi/` 由 `.gitignore`
排除（第 210–211 行），是本地运行态：改它们不产生提交，新 clone 也不会带上，需要本地重建。
`.claude/RESUME.md` 与 `.claude/settings.local.json` 由 `.git/info/exclude` 忽略，
不应作为共享配置提交。
