---
paths:
  - "tests/**/*.py"
---

# 测试规则

## 运行方式

```bash
uv run pytest tests/engine/kv_cache/test_kv_layout.py -q   # 单文件
uv run pytest tests/kernels -q                             # 单子系统
uv run pytest tests -q                                     # 全量
uv run pytest tests -q -m "not gpu"                        # CPU-only 快回归（约 10s）
```

## Marker 契约

marker 在 `pyproject.toml` 注册，**语义由 `tests/conftest.py` 兑现**，不是装饰用的标签：

| marker | 含义 | 谁来跳过 |
| --- | --- | --- |
| `gpu` | 需要真实 CUDA（Triton kernel、CUDA graph、设备张量、真引擎） | 根 conftest 的 `pytest_collection_modifyitems`：无 CUDA 时自动跳过 |
| `optional` | 需要本地模型、数据集或可选依赖 | 各用例自己的 `skipif`——条件因用例而异（模型路径、环境变量、第三方包），无法集中裁决 |
| `slow` | 不进默认快回归的长耗时用例 | 只作 `-m` 过滤用 |
| `distributed(num_gpus)` | 需要指定数量的 GPU | 同 `gpu`，另需人工确认卡数 |

**新增需要 CUDA 的用例只加 `@pytest.mark.gpu`，不要再写
`skipif(not torch.cuda.is_available())`。** 两者并存会让 `-m "not gpu"` 与实际可运行
集合脱节——曾经有 192 个用例只有 skipif 没有 marker，导致 `-m "not gpu"` 名义上过滤了
GPU 用例、实际仍在跑真实 CUDA。整文件都需要 GPU 时用模块级 `pytestmark = pytest.mark.gpu`；
文件内混合时逐条标注。

判断某条用例是否真需要 GPU，用实测而不是读代码：

```bash
CUDA_VISIBLE_DEVICES="" uv run pytest tests -q    # 失败集合即缺 marker 的用例，应恒为 0 failed
```

marker 名字打错（`gpuu`）不会静默失效：`pyproject.toml` 的 addopts 开了
`--strict-markers`，未注册的 marker 在收集期直接报错。

## CI 闸门（`.github/workflows/ci.yml`）

GitHub 免费 runner 没有 GPU，CI 装 CPU 版 torch 后跑三道闸门：`compileall`、
`-m "not gpu"` 快回归、无 CUDA 全量回归。**第三道就是上面那条自检命令的机器版**——
漏标 marker 的新用例在 CI 失败，而不是等别人在无卡机器上跑全量才发现。

CI 环境与开发环境有意不同，改依赖时注意：

- 依赖清单由 `scripts/ci_requirements.py` 从 `pyproject.toml` + `uv.lock` 推导。
  新增运行期依赖只改 `pyproject.toml`；只在 GPU 上才用得到的依赖要确认它不会被
  CPU runner 装（脚本的 `EXCLUDED` / `CI_EXTRAS` 是唯一的裁决点）。
- CI 不装 `quant` / `marlin` extra（绑 CUDA 轮子），装 `dev` + `eval`。
- 新增在**模块级** import 可选依赖的测试文件，要用 `pytest.importorskip` 兜底，
  否则该依赖缺失时是收集错误而不是跳过，会让整个 CI 红掉。
- 覆盖率只报告不设阈值：GPU 路径在 CPU runner 上按 marker 跳过，设阈值等于把
  「这台机器跑不到」记成「没测」。

CI 绿不等于全量回归通过。kernel 数值、CUDA graph、真模型 e2e 仍只能本地验证，
交付前照旧跑 `uv run pytest tests -q`。

## 目录归类

测试按**主要被测对象**落到子系统目录，不按 import 了哪个模块归类：

| 目录 | 承担 |
| --- | --- |
| `tests/basic_correctness/` | 跨子系统的基础生成正确性 |
| `tests/benchmarks/` | `benchmarks.*` 的 schema、统计、配置、字节账与 CLI helper |
| `tests/engine/` | scheduler、sequence、runner、async engine、step-loop 语义 |
| `tests/engine/kv_cache/` | layout、backend、block manager、prefix、retention、eviction |
| `tests/kernels/` | kernel correctness 与独立数值 oracle |
| `tests/quantization/` | artifact、dispatch、loader、RTN/SmoothQuant、W4A16/W8A8 层 |
| `tests/speculative/` | proposer、sampler、verification 与完整投机路径 |
| `tests/distributed/`（含 `pd/`） | 分布式初始化、PD、TP 等价性 |
| `tests/entrypoints/` | server / API / 子进程协议 |
| `tests/evals/` | 质量评测、recovery、lm-eval adapter、needle probe |
| `<subsystem>/e2e/` | 需真模型或完整链路，但仍属该子系统 |
| `tests/helpers/` | 跨用例共享的纯函数（非收集目标，是可 import 的包） |

`tests/benchmarks/` 只验证 benchmark 的 correctness 与协议，**不得写性能阈值断言**；
实际性能程序留在 `benchmarks/`。

测试子目录没有 `__init__.py`，靠 `--import-mode=importlib` 收集；`tests/helpers/`
是例外——它是被 import 的真实包，不是收集目标。仓库根由
`pyproject.toml` 的 `pythonpath` 提供，测试内若要自行拼根路径，用与自身深度匹配的
`Path(__file__).resolve().parents[N]`，不要沿用平铺时期的 `.parent.parent`。

## 共享设施（先复用再自己写）

需要 setup/teardown 语义的进 `tests/conftest.py` 写成 fixture；不依赖 pytest 上下文的
纯函数进 `tests/helpers/`，用例里 `from helpers import ...`（`tests/` 在 pythonpath 上）。
**不要 `from conftest import ...`**：conftest 已被 pytest 作为插件加载，再普通导入一次
会产生两个模块对象，模块级状态随之分叉。

- `engine_factory` fixture：构造引擎并保证失败时也释放。**同进程串行建多个引擎必须
  显式退出**，否则 KV cache 按剩余显存分配会失败。不要手写 `del engine`。
- `helpers.close_engine(engine)`：幂等释放，可在测试中途提前调用。
- `_reap_leaked_process_group`：module 级兜底销毁进程组。直接构造 `ModelRunner`
  的测试若泄漏默认进程组，会让后续文件报 "initialize the default process group twice"。
  允许模块内共享进程组，但不允许泄漏到下一个文件。
- `TORCH_COMPILE_DISABLE=1` 在 import torch 前设置。这意味着测试里的 eager 舍入
  **不等于**生产 Inductor 路径，涉及融合核数值时要在断言注释里点明这个差异。

## 编写要求

- 覆盖正常流程、边界条件与错误恢复；随机用例固定 seed。
- 断言写出实际值与期望值，便于失败时直接定位，不要只 `assert ok`。
- 测试不能与被测实现共享同一个 helper 推导期望值（见 `.claude/rules/kernels.md`
  的 oracle 独立性）。
- 新增功能与测试同步提交；确实无法覆盖的部分，在结果或 spec 里写明"未覆盖"及原因。
