# Stage 3 W8A8 执行日志

执行手册：`docs/superpowers/plans/2026-07-21-stage3-w8a8-ai-code-execution.md`
技术设计：`docs/superpowers/specs/2026-07-21-stage3-w8a8-activation-design.md`

本文件是逐 Task 的交接记录。每个 Task 完成后追加一节，格式见执行手册 §4.5。
未打钩的 Task 一律视为未开始或未通过完成门，不得在别处宣称完成。

## 总进度

- [x] **Task 0** 实验协议与 artifact schema
- [ ] **Task 1** W/A 误差归因与激活画像
- [x] **Task 2** Triton 动态 per-token A8
- [ ] **Task 3** SmoothQuant、校准与 W8A8 导出
- [ ] **Task 3B** SpinQuant/旋转条件 oracle（默认跳过，仅精度门触发时执行）
- [ ] **Task 4** artifact inspect、storage prepare 与 loader
- [ ] **Task 5** QuantLinear 预量化输入接口
- [ ] **Task 6** RMSNorm/SwiGLU producer fusion
- [ ] **Task 7** dispatch profile、graph safety 与可观测性
- [ ] **Task 8** 端到端 benchmark、回归与结论

下一个解锁的 Task：**Task 1**（误差归因）。Task 1 完成后解锁 Task 3。

> 注意：`docs/` 整个目录被 `.gitignore:197` 忽略，本文件与所有 Stage 3 结果只存在于工作区，
> 不会进入版本控制。这是仓库既有选择（既有 docs 是在该规则之前入库的），未擅自改动。

---

## Task 0 — 实验协议与 artifact schema

**结果：完成（完成门全部通过）**

### 环境与版本

| 项 | 值 |
|---|---|
| git revision | `652be23`（未提交，改动留在工作区） |
| 任务前已 dirty | `.gitignore`、`benchmarks/eval_harness.py`、`myvllm/quant/rtn.py` |
| 本 Task 新增 | `myvllm/quant/artifact.py`、`benchmarks/protocol.py`、`configs/benchmarks/stage3-w8a8.json`、`tests/test_quant_artifact.py`、`tests/test_benchmark_protocol.py`、`docs/quantization/w8a8-artifact-format.md`、本文件 |
| 本 Task 修改 | `pyproject.toml`、`uv.lock` |
| Python / Torch / Triton / CUDA | 3.12 / 2.8.0+cu128 / 3.4.0 / 12.8 |
| GPU / 驱动 | RTX 4070 SUPER (Ada sm_89, 12GB) / 610.43.02 |

输入 artifact：无（Task 0 是纯协议层，不消费任何量化产物）。

### 命令与结果

```bash
# 任务前基线（区分"任务前已存在"与"本任务引入"）
.venv/bin/python -m pytest tests/test_eval_harness.py tests/test_quant.py \
    tests/test_int8_gemm.py tests/test_quantized_linear.py -q      # 12 passed

# 定向测试（先红后绿：实现前为 ModuleNotFoundError，实现后全绿）
.venv/bin/python -m pytest tests/test_quant_artifact.py \
    tests/test_benchmark_protocol.py -q                            # 65 passed

# 相邻回归
.venv/bin/python -m pytest tests/test_eval_harness.py tests/test_quant.py \
    tests/test_int8_gemm.py tests/test_quantized_linear.py \
    tests/test_rtn_quant.py -q                                     # 34 passed
```

passed 65 / failed 0 / skipped 0（定向）；passed 34 / failed 0 / skipped 0（回归）。

原始结果：本 Task 只产协议代码与 schema，无 benchmark 数字，故无 JSONL/CSV。

### 完成门结论

| 完成门（手册 §5.4） | 结论 | 证据 |
|---|---|---|
| 同一输入两次输出字节一致 | ✅ pass | `test_canonical_json_written_twice_is_byte_identical`、`test_canonical_json_is_byte_stable_regardless_of_key_order`、`test_write_jsonl_atomic_is_byte_stable` |
| 任一文件篡改可定位到具体文件 | ✅ pass | `test_validate_artifact_files_locates_tampered_file`（异常含文件名与期望/实际 hash）、`..._reports_missing_file`、`..._reports_size_mismatch` |
| 缺环境/seed/数据指纹不得标为正式结果 | ✅ pass | `test_missing_environment_or_seed_is_not_official`（9 个字段逐一参数化）、`RunManifest.is_official` |
| 原有量化测试无回归 | ✅ pass | 上述 34 passed |

补充覆盖：缺字段、未知字段、未知枚举、未知 major/minor 版本、重复模块、
ignored↔fallback 冲突、manifest 自引用、路径逃逸、非有限浮点、写失败不留残渣、
数据指纹顺序敏感性。

### 与手册的偏差（均为必要，已记录）

1. **`DispatchProfileError` 未在本 Task 定义。** 手册 §4.4 把三个异常类型列在"全局
   约定"里，但 Task 0 的文件范围不含 dispatch。为它单建一个只有一行的模块属于占位式
   代码，故推迟到 Task 7 的 `myvllm/quant/dispatch.py` 一并落地。本 Task 只定义
   `QuantConfigError` 与 `QuantArtifactError`。
2. **`uv.lock` 采用定点编辑而非全量 re-resolve。** 执行 `uv lock` 后出现大范围漂移
   （numpy 2.4.6→2.2.6、fsspec 2026.6.0→2026.4.0，并新增 gptqmodel/torchvision/torchao
   等 40 余个包）。经核查，**这是任务前就已存在的问题**：`uv lock --check` 在改动
   `pyproject.toml` 之前就已判定 lockfile 过期——`quant` extra 是上游提交
   `d3653a8` 引入的，当时未同步 lock；而已安装环境里的 numpy 实际是 2.2.6，与
   `pyproject.toml` 一致、与旧 lock 不一致。手册 §5.2 要求"如果 lock 解析导致其他包
   版本漂移，停止并记录，不顺手升级环境"，故只手工向 `nano-vllm-opt` 段的
   `dependencies` 与 `requires-dist` 各加一行 `safetensors`，最终 diff 为 +2 行、
   **零包版本变化**（已用 `name`/`version` 全量 diff 验证）。
   **遗留问题**：`uv.lock` 整体仍与 `pyproject.toml` 不一致，需要一次独立的
   lock 刷新任务处理，不在 Stage 3 范围内。
3. **公共接口有必要扩充。** 手册列出的接口全部实现，另加：
   `dump_canonical_jsonl` / `load_json_object` / `check_exact_keys`（供 benchmark 层复用
   同一份原语，避免两处各写一遍原子写与校验）、`build_artifact_files`（Task 3 导出侧
   需要）、`load_calibration_manifest`、`load_benchmark_config` / `config_fingerprint` /
   `resolve_model_path`（`--config` 入口所需）。
   `build_run_manifest()` 增加 `dataset_fingerprint` / `warmup` / `repeats` 三个
   关键字参数：数据指纹描述的是实际喂进模型的样本，无法从配置文件推断。
4. **`docs/quantization/` 为新建目录**（此前量化文档散在 `docs/` 根下）。

### 关键设计决定

- **激活 scale = FP32，权重 scale = FP16，两个字段分开声明。** 合成一个
  `scale_dtype` 会让"改了 A scale 精度"在产物里无迹可寻。这一契约升级由 Task 2 落到代码。
- **严格拒绝未知字段与更高 minor 版本。** 未来的 `rotation` 能力（Task 3B）必须靠版本
  号让旧 loader 硬失败，而不是被忽略后加载出错误权重。
- **manifest 不哈希自身**，`files[]` 的路径不得逃逸根目录。
- **工作区脏不影响 `is_official`。** Stage 3 全程不自动 commit，脏是常态；把脏当作
  "结果不正式"会让每一份 Stage 3 数字都失效。

### 未解决问题

- `uv.lock` 与 `pyproject.toml` 的既有不一致（见偏差 2），待独立任务处理。
- `configs/benchmarks/stage3-w8a8.json` 中 `models.w8a8` 指向的
  `~/huggingface/Qwen3-4B-w8a8-v0.1.0` 尚不存在，由 Task 3 导出后才可用。

### 解锁

Task 1（误差归因）与 Task 2（Triton A8）已解锁，可并行。

---

## Task 2 — Triton 动态 per-token A8

**结果：完成（完成门通过）**

### 环境与版本

git revision `652be23`（未提交）。GPU/驱动/框架同 Task 0。
输入 artifact：无（本 Task 只动 kernel 与量化入口，不消费量化产物）。

| 变更 | 文件 |
|---|---|
| 新增 | `myvllm/kernels/triton_quant.py`、`benchmarks/benchmark_activation_quant.py` |
| 修改 | `myvllm/layers/quant.py`、`tests/test_quant.py`、`tests/test_tp_quant_equivalence.py` |

未越界：`layers/linear.py` 一行未改——`int8_gemm()` 的 epilogue 本来就把 `a_scale`
提升到 FP32 再用，激活 scale 从 FP16 换成 FP32 对它是透明的。

### 命令与结果

```bash
.venv/bin/python -m pytest tests/test_quant.py -v                    # 61 passed
.venv/bin/python -m pytest tests/test_quant.py tests/test_tp_quant_equivalence.py \
    tests/test_int8_gemm.py tests/test_quantized_linear.py tests/test_w4a16_linear.py \
    tests/test_rtn_quant.py tests/test_quant_artifact.py \
    tests/test_benchmark_protocol.py tests/test_kernels.py -q        # 167 passed
MYVLLM_TEST_MODEL=~/huggingface/Qwen3-0.6B \
    .venv/bin/python -m pytest tests/ -q --ignore=tests/test_pd_consistency.py
                                                                    # 257 passed, 1 skipped
.venv/bin/python -m benchmarks.benchmark_activation_quant \
    --config configs/benchmarks/stage3-w8a8.json                    # 门禁通过
```

先红后绿：`tests/test_quant.py` 在实现前是 `ModuleNotFoundError`，
中途因 Triton 不允许 `@jit` 读非 constexpr 全局量而 58 failed，修正后 61 passed。

原始结果：

- `docs/superpowers/results/data/stage3/activation-quant-latency.jsonl`（64 个测量点）
- `docs/superpowers/results/data/stage3/activation-quant-run-manifest.json`（`official: true`）
- `docs/superpowers/results/stage3-activation-quant-kernel.md`（由 JSONL 生成）

### 完成门结论

**完成门（手册 §7.3）：M≥32 逐点快于旧 PyTorch 算子链 —— ✅ 通过，48/48 个受门点全部更快。**

| 口径 | 最小 | 中位 | 最大 |
|---|---:|---:|---:|
| kernel 加速比（M≥32，48 点） | 2.50x | 3.36x | 4.26x |
| eager 墙钟加速比（M≥32） | 1.28x | 1.67x | 10.42x |
| kernel 加速比（M=1，只报告） | 2.33x | — | 3.76x |

M=1 也快 2.3~3.8x，但这不改变 decode 的结论：decode 的瓶颈在 M=1 的 INT8 GEMV，
不在量化 kernel，Stage 3 不拿它当性能门。

### 计时口径的一次修正（重要）

第一版 benchmark 每轮 `end.synchronize()` 后再记录事件，量出的是一条 ~30.7us 的平地板，
所有 shape/M 都一样——那是 Python 侧 launch 开销，不是 kernel 时间：逐轮同步把 GPU 队列
抽干，下一轮 start 事件落在空闲流上，于是等待 Python 提交 kernel 的时间被算进了"kernel
耗时"。同一 kernel 三种口径实测：

```text
逐轮同步事件计时   32.8 us   ← 量的是 Python
批量摊薄           24.2 us   ← 还是 Python（CPU 提交比 GPU 执行慢）
triton do_bench     4.2 us   ← kernel 真实耗时
```

改用 `triton.testing.do_bench`（轮间不同步让队列保持满、每轮清 L2）。同时保留 eager
墙钟列，因为 `run_model()` 对 prefill 一律走 eager，launch 开销在 prefill 上是真实成本。

### 关键实现决定

- **舍入用 `rint`（round-half-to-even）**，不用参考实现的 `floor(x + 0.5)`。后者对负数与
  .5 的语义与 `torch.round` 不一致，会产生系统性偏差；实测 `rint` 下 Triton 与 FP32
  参考的量化值差 **0 LSB**（门限是 ≤1），scale 逐位相等。
- **两遍分块**（第一遍求 absmax、第二遍量化），不一次性读进寄存器：K 最大 9728，
  一次展开会 spill。BLOCK_K/num_warps 交给 autotune，key 为 K。
- **全零行 `q=0, scale=1.0`**，废弃旧的 `clamp(min=1e-8)`：1e-8 低于 FP16 最小非规格数，
  转 FP16 时归零，守卫等于没写。
- **激活 scale 契约升级为 FP32**，权重 scale 保持 FP16，两者在
  `tests/test_tp_quant_equivalence.py` 的调用点被分别断言，防止混用。

### 未解决问题

- autotune 在首次遇到新 K 时会试跑各配置。Task 7 的 CUDA graph 专项测试必须确保
  这一步发生在 capture 之外（`tests/test_quant.py` 的 graph 用例已按此写法 warmup）。
- `quant_per_token_triton` 每行一个 program，M 很小时 SM 占用率低。当前 M=1 已比旧实现
  快 2.3x，暂不优化；若 Task 8 的 decode 数据显示它进入瓶颈，再考虑行内切分 + 两级归约。

### 解锁

Task 1（误差归因）。Task 5（QuantLinear 预量化输入）还需要 Task 4，暂不解锁。

---

## Task 0 补强审查 — 2026-07-22

**结果：通过。** 本轮只补强 Task 0 协议层，不修改 Task 2 kernel 与性能口径。

### 修正内容

- `CalibrationManifest` 对回放必填字符串、64 位小写 SHA256、真正的整数和带时区
  ISO-8601 时间做严格校验；JSON boolean 不再能冒充 seed/样本数。
- `RunManifest` 区分“字段缺失”和“字段格式错误”：前者仍可落为非正式探索结果，后者
  fail-fast；配置指纹必须与内嵌配置内容一致。
- `RunManifest.from_json()` 严格拒绝未知/缺失字段，并重新计算 `official` 与
  `missing_for_official`，防止落盘后的派生结论与事实字段不一致。
- `stage3-w8a8.json` 在入口完整校验嵌套结构、矩阵正整数、dtype/case 白名单、shape、
  alpha 和精度门范围，避免长任务运行中途才因错误配置失败。
- artifact 格式文档与本执行日志作为轻量交付物强制纳入版本控制；大型原始结果继续忽略。

### 本地验证

```bash
.venv/bin/python -m pytest tests/test_quant_artifact.py \
    tests/test_benchmark_protocol.py -q                         # 101 passed
.venv/bin/python -m pytest tests/ -q \
    --ignore=tests/test_pd_consistency.py                       # 293 passed, 1 skipped
.venv/bin/python -m black --check myvllm/quant/artifact.py \
    benchmarks/protocol.py tests/test_quant_artifact.py \
    tests/test_benchmark_protocol.py                            # pass
.venv/bin/python -m isort --profile black --check-only \
    myvllm/quant/artifact.py benchmarks/protocol.py \
    tests/test_quant_artifact.py tests/test_benchmark_protocol.py # pass
```

首轮新增反例先得到 22 个 manifest/calibration 失败和 7 个嵌套配置失败；复审再补了
字符串冒充数组、零 repeats 与计数强制转换等 4 个边界，实现后全部转绿。完整回归只有
既有的 FastAPI/Starlette 弃用警告，无新增 warning。
