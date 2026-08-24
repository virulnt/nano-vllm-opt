---
paths:
  - "tests/**/*.py"
---

# 测试规则

## 运行方式

```bash
uv run pytest tests/engine/kv_cache/test_kv_layout.py -q
uv run pytest tests/kernels -q
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

## Marker 契约

`pyproject.toml` 注册 marker；`tests/conftest.py` 负责兑现 `gpu`：无 CUDA 时自动跳过。
新增需要 CUDA 的用例只加 `@pytest.mark.gpu`，不要再写
`skipif(not torch.cuda.is_available())`。`optional` 只用于模型、数据或可选依赖；`slow`
只用于 `-m` 过滤；`distributed(num_gpus)` 还需人工确认卡数。

## 目录归类

`tests/` 整体由 `.gitignore` 排除，只在本机保留；改动不会进入 `jj status`，但 `benchmark/`
与 CI 之外的全部验证都依赖它。测试按主要被测对象分类：`basic_correctness/`、`engine/`、
`engine/kv_cache/`、`kernels/`、`quantization/`、`speculative/`、`distributed/`、
`entrypoints/`、`benchmarks/`（测量 harness、worker 与它们的测试，规则见
`rules/benchmarks.md`）。`tests/helpers/` 是可 import 的共享纯函数包，不是收集目标。

## 编写要求

- 覆盖正常流程、边界条件与错误恢复；随机用例固定 seed。
- 断言写出实际值与期望值，不能只写 `assert ok`。
- 测试不能与被测实现共享同一个 helper 推导 oracle。
- `TORCH_COMPILE_DISABLE=1` 在导入 torch 前设置；eager 舍入不等于生产 Inductor 路径。