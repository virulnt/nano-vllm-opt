---
title: 性能测试
status: maintained
---

# 性能测试

benchmark 辅助模块和对应测试统一位于 `tests/benchmarks/`，只通过 pytest 运行：

```bash
uv run pytest tests/benchmarks -q
```

仓库根不提供独立 benchmark 入口。历史测量数字见 `results/`；它们是只读快照，不能用
当前工作树重跑或外推为当前性能结论。