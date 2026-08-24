---
name: jj-publish-spec
description: 把已确认实施计划（本地 `.superpowers/plans/`）的成果发布到 Git main——保留 jj 分层 change，另建一条平行单提交并推送。当用户说发布、上主干、推 main、把这个 spec 的实现提交上去，或要求准备 Git-facing 提交时使用。日常 commit、describe、查看状态不要调用，那些看 `rules/version-control.md`。
---

# 向 Git main 发布 spec 实施结果

对已确认的实施计划（本地 `.superpowers/plans/`），默认保留计划内的 jj 分层 change，并只准备一条
Git-facing 单提交；用户明确要求不同提交边界时才例外。

核心约束是**不对原栈执行 `jj squash`**：squash 会移动变更并废弃原 source change，等于毁掉
分层记录本身。正确做法是建立一条与原栈平行的单提交，再只移动/推送该提交的 bookmark。

## 六步

1. 开始实施 spec 时，将首个 change 的父提交 `<base>` 保存为当时 `main` 所指向的**具体、不可变 commit ID**（不得在发布时重新以符号 `main` 解析）；完成后将原栈顶 `<top>` 同样解析为具体 commit revision。确认原栈均为用户所有。
2. 用 `jj new <base> -m '<中文提交描述>'` 创建平行的空 change；再执行
   `jj restore --from <top> --into @`，只复制 `<top>` 的树内容，不改写原栈。
3. 用 `jj bookmark create <temporary-name> -r @` 为该单提交建立 Git-facing ref。在
   colocated 仓库中，jj bookmark 自动映射到本地 Git ref。
4. 必须以 `jj diff --from <top> --to @ --summary` 验证无输出，并人工检查提交说明符合标题、
   空行与项目符号格式。新 change 的描述例如：
   ```text
   feat: <本计划交付物>

   - <能力或行为变化>
   - <能力或行为变化>
   - <验证或兼容性边界>
   ```
5. 经用户明确授权后，先 `jj git fetch --remote origin`，并以 `jj log -r 'main@origin | main | <temporary-name>'` 确认 **`main@origin == <base>`**。这要求 publication commit 的父提交仍是已记录的 spec base；若远端已前进，停止发布，改以新的 `main@origin` 为 base 重新创建并验证平行 publication commit，禁止强推。确认后执行 `jj bookmark set main -r <temporary-name>`（不加 `--allow-backwards`），依次运行 `jj git push --remote origin --bookmark main --dry-run` 与实际 push。
6. 确认 `main`、`main@git`、`main@origin` 都指向该单提交后，仅忘记未推送的临时 bookmark：
   `jj bookmark forget <temporary-name>`。`forget` 不会向 remote 传播删除；临时 bookmark 已推送时，不得静默清理，须经用户明确授权后再处理远端 ref。

## 发布之后

push 后若工作副本因 `main` immutable 自动变成空 child，属于正常 jj 行为，不需要处理。

提交说明格式、jj/git 命令的授权边界与禁用清单见 `.claude/rules/version-control.md`。
