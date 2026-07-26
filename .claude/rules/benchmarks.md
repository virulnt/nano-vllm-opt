---
paths:
  - "benchmark/**"
  - "tests/benchmarks/**/*.py"
---

# Benchmark 规则

性能优化只有在测量方法可信时才算完成。

## 入口分工

```bash
uv run python -m benchmark.experiments pilot --out data/readme-run
uv run python -m benchmark.experiments pilot --out data/readme-run --resume  # 中断后续跑，跳过同指纹已成功的格
uv run python -m benchmark.experiments render --batch data/readme-run
uv run pytest tests/benchmarks -q
```

- `benchmark/` 是入库的编排层：`experiments.py`（pilot / render）、
  `readme-full.json`（完整固定工作点）、`config.py`（四张表的臂、配对键、允许差异字段、样本门槛）、
  `orchestrator.py` 与 `summary.py`。它不含测量逻辑，也不复制。不依赖引擎运行的 workload
  定义同样入库在这里，否则 README 的数据无法从仓库复现：Table 2 的 Mooncake trace 适配
  （`mooncake_trace.py`：截断、hash→token 合成、trace / engine 两种 oracle）。trace 文件本身
  不入库，放 `data/mooncake/`，由 `readme-full.json` 的 `trace_url` 与 `trace_sha256` 定位并校验。
- 测量实现与 worker 在本地保留的 `tests/benchmarks/`（`readme_fp8_worker.py`、
  `bench_serving.py`、`hybrid_swap_bench.py`、`ppl_eval.py`、`steploop.py`、`serving_metrics.py`
  等），`benchmark/` 通过 `WorkerRequest` 子进程调用它们。改 worker 输出字段时同步改
  `orchestrator.py` 的 observation 提取与 `summary.py` 的汇总。
- 每格落盘前 `check_resolved` 核对请求配置与真实 Config；Table 1 另由 `check_fusion_wiring`
  核对模型自报的 `producer_fusion_capability.gdn_decode_norm_in_core` 与回填的
  `gdn_decode_core_backend` 一致。它只证明接线配置，不证明 GatedNorm 变体 kernel 已执行。
- `pilot` + `render` 是唯一的 README 流程：完整矩阵由 `readme-full.json` 固定；样本量不足
  只降级为 warnings，不挡汇总。README 数字与本地
  `benchmark/results/optimization-report.md` 的历史数字都不是当前工作树可重跑结果。

## 测量纪律

- 记录 GPU、CUDA、PyTorch、Triton、模型、dtype、shape、batch、context、配置与 commit。
  `tests/benchmarks/protocol.py` 已实现 run manifest、结构化落盘与数据指纹——**复用它，
  不要自己另写一套记录格式**。答不上“哪个 revision / 哪块卡 / 哪个 seed / 哪份数据 /
  什么命令”的运行不能标 `is_official`。
- 区分首次运行、autotune、冷启动与稳态。Triton 新 key 的调优时间不得计入稳态延迟。
  **warmup 里做完的重活仍可能污染紧随其后的第一次计时**——FP8 GEMM 运行时 auto_probe
  探测曾是这类问题的实例（15 个 M 点 × 2 后端 × 4 shape 的真实 GEMM 让首次预填充多花
  约 20 ms），该机制已删除，`w8a8_fp8_gemm_backend` 现在只接受显式后端名，不再运行时实测；
  这条原则本身仍适用于其他 warmup 阶段可能悄悄完成的重活。
- CUDA 测时用正确同步；kernel 微基准优先 CUDA Event 或成熟 benchmark helper。
- 至少报中位数；有抖动时补 P90/P95 与样本数，不只报最快一次。
- GEMV/GEMM 带宽测试轮换足够大的输入或权重，避免 L2 驻留制造不可能的峰值带宽
  （对照 `tests/benchmarks/test_bandwidth_account.py` 的账面口径）。
- 对比必须固定非目标变量：模型、输入、显存池、CUDA graph 状态、采样参数、warmup。
- OOM、失败格与异常结果保留原始错误证据，不允许删掉后只展示成功样本。

## 结果落盘约定

JSONL/CSV 是结果事实源，Markdown 由脚本从中生成。多进程运行沿用
`tests/benchmarks/protocol.py` 的约定：子进程只往 stdout 打一行带固定前缀的 JSON
（`RESULT_PREFIX`），父进程收齐后一次性原子写。不实现跨进程原子 append。

**写结果文件一律走 `protocol.write_result_document(path, payload, config=...)`**，
不要手写 `open(path, "w") + json.dump`。它做两件手写版本做不到的事：落盘是原子的，
以及每份结果旁边必有一份 `<结果名>.manifest.json`，记下 commit、脏文件、GPU、驱动、
Torch/Triton/CUDA 版本、seed、warmup/repeats、完整命令行与配置指纹。

`payload` 的结构由各 benchmark 自己定，函数不包装也不改写——各家的表形状本来就不同，
强行统一只会多一层无意义的封装。要统一的是**运行身份**，因为只有它需要跨 benchmark
横向比对「这两张表是不是同一次环境跑的」。

跑的是 compressed-tensors 产物时额外传 `artifact_path=`，manifest 会连产物的
version triple 一起记下（如 `kv_engine_scan`）；原精度模型没有 artifact manifest 可读，
把路径记进 `config` 参与指纹即可（如 `eviction_matrix`）。

## INT8 KV 融合注意力的必须对照

至少三档，缺一不可：

1. FP16 KV + 既有 attention kernel；
2. INT8 KV → 完整 FP16 临时张量 → 既有 kernel；
3. INT8 KV fused kernel。

不得用理论估算代替第二档的真实实现，也不得把容量收益写成计算吞吐收益。

## 结论边界

- kernel 加速 ≠ 端到端加速，需解释其在 TTFT / TPOT / 吞吐 / 最大并发中的映射。
- 显存容量提升 ≠ 物理页已回收，必须区分逻辑裁剪与真实内存回收。
- passkey、GSM8K、LongBench 只支持其覆盖范围内的质量结论。
- 没测到的路径写“未覆盖”，不推断无损。
