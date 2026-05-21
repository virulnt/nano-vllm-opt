# 工具与 MCP 选择

本规则不带 `paths:`，由 Claude Code 常驻加载；Pi 在需要外部检索或不确定工具边界时按
`AGENTS.md` 显式读取。

按任务需要选择，不做“每次全调用”的仪式。文档类工具不可用时可降级到本地搜索或官方文档，
但要说明降级方式；缺的是硬件、模型、数据或执行路径这类影响验证的能力时，按 `CLAUDE.md`
「停止条件」停下，不凑合。

- 外部信息：`context7`（PyTorch / Triton / Transformers / compressed-tensors 官方 API）、
  `exa`（论文、上游实现与外部研究；本地问题先搜代码）、`github`（nano-vLLM / vLLM 上游实现，
  不假定与本分支兼容）、`huggingface-skills`（checkpoint、tokenizer、量化 metadata 的真实结构）。
  外部检索先提出一个可证伪的问题，优先读取 Exa 的相关摘要 / highlights；摘要不足以裁决时才取
  全文。引用需记 URL、版本或 commit 与适用边界；找不到证据时保留“未知”，不以摘要或常识补全。
- `code-review` / `code-simplifier`：M/L 完成后审查与局部清理；简化不得改算法、数据布局或
  性能路径，改完重跑测试。
- `.codegraph`：快速定位符号与影响范围，关键结论回到实际代码确认。

Gmail、Calendar、Drive、chrome、Composio 等仅在用户明确要求时使用。
