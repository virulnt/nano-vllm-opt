---
trigger: 任何 VCS 操作前——查看工作状态、准备提交建议、管理 workspace、执行任何 jj/git 命令
---

# 版本控制（Jujutsu）

本检出用 Jujutsu（`jj`）作为主 VCS 接口；Git 只作底层兼容层与 GitHub transport。
开始工作前先跑 `jj status`、`jj diff --summary` 与必要的 `jj log`，以 `jj` 的
working-copy change 和 DAG 为准，不以 Git index 判断工作状态。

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

## 保留 jj 分层记录、向 Git main 发布单提交

当用户明确要求保留一组 jj change 的分层记录，但只向 Git `main` 发布一个 squash
commit 时，**不得**对原栈执行 `jj squash`；它会移动变更并废弃原 source change。应建立
一条与原栈平行的单提交，再只移动/推送该提交的 bookmark：

1. 记录原栈顶 `<top>` 和其首个 change 的父提交 `<base>`，确认原栈均为用户所有。
2. 用 `jj new <base> -m '<中文提交描述>'` 创建平行的空 change；再执行
   `jj restore --from <top> --into @`，只复制 `<top>` 的树内容，不改写原栈。
3. 用 `jj bookmark create <temporary-name> -r @` 为该单提交建立 Git-facing ref。在
   colocated 仓库中，jj bookmark 自动映射到本地 Git ref。
4. 必须以 `jj diff --from <top> --to @ --summary` 验证无输出，才可发布。
5. 经用户明确授权后，先 `jj git fetch --remote origin`；确认远端 `main` 未前进且
   `<base>` 是 `main`，然后 `jj bookmark set main -r <temporary-name>`，依次运行
   `jj git push --remote origin --bookmark main --dry-run` 与实际 push。
6. 确认 `main`、`main@git`、`main@origin` 都指向该单提交后，删除未推送的临时 bookmark：
   `jj bookmark delete <temporary-name>`。若临时 bookmark 已推送，删除它还须显式 push
   该删除操作。

`jj status` 会把当前 working-copy change 显示为 changes；这不等于 Git index 中存在未
提交内容。push 后若工作副本因 `main` immutable 自动变成空 child，属于正常 jj 行为。

不要假定 agent 配置被忽略：本仓库将共享的 `AGENTS.md`、`CLAUDE.md`、`.claude/` 与 `.pi/`
纳入版本控制，它们的改动会出现在 `jj status`。本地运行态（例如 `.claude/RESUME.md`、
`.claude/settings.local.json`）由本机 exclude 忽略，不应作为共享配置提交。
