---
paths:
  - "benchmarks/**/*.py"
  - "configs/benchmarks/**"
  - "bench.py"
  - "tests/benchmarks/test_protocol.py"
  - "tests/benchmarks/test_bandwidth_account.py"
  - "tests/benchmarks/test_eviction_overhead.py"
---

# Benchmark 规则

性能优化只有在测量方法可信时才算完成。

## 常用入口

```bash
uv run python -m benchmarks.perf_matrix --fp "$FP" --w8a8 "$W8A8"
uv run python -m benchmarks.kv_decode_kernel_bench          # decode kernel 微基准
uv run python -m benchmarks.eviction_overhead               # 驱逐开销
uv run python scripts/eval_recovery.py --fp "$FP" --w8a8 "$W8A8" --tasks gsm8k --limit 200
```

`results/*.md` 里的复现命令用等价的 `.venv/bin/python -m ...` 形式记录，沿用即可。

## 测量纪律

- correctness 与 benchmark 使用独立入口或明确分离的阶段，不要在同一次运行里混算。
- 记录 GPU、CUDA、PyTorch、Triton、模型、dtype、shape、batch、context、配置与 commit。
  `benchmarks/protocol.py` 已实现 run manifest、结构化落盘与数据指纹——**复用它，
  不要自己另写一套记录格式**。答不上“哪个 revision / 哪块卡 / 哪个 seed / 哪份数据 /
  什么命令”的运行不能标 `is_official`。
- 区分首次运行、autotune、冷启动与稳态。Triton 新 key 的调优时间不得计入稳态延迟。
  **warmup 里做完的重活仍可能污染紧随其后的第一次计时**：FP8 的 `auto_probe`（15 个 M 点
  × 2 后端 × 4 shape 的真实 GEMM）发生在 warmup 阶段，却让第一次预填充多花约 20 ms
  （实测，见 `results/system/w8a8-fp8/report.md` 2.7）。跑 FP8 性能前先确认
  `~/.cache/nano-vllm-opt/fp8_gemm_auto_probe.json` 已有该形状条目，或用
  `NANO_VLLM_FP8_AUTO_PROBE_CACHE` 显式控制冷暖并在结论里标明是哪一档。
- CUDA 测时用正确同步；kernel 微基准优先 CUDA Event 或成熟 benchmark helper。
- 至少报中位数；有抖动时补 P90/P95 与样本数，不只报最快一次。
- GEMV/GEMM 带宽测试轮换足够大的输入或权重，避免 L2 驻留制造不可能的峰值带宽
  （对照 `tests/benchmarks/test_bandwidth_account.py` 的账面口径）。
- 对比必须固定非目标变量：模型、输入、显存池、CUDA graph 状态、采样参数、warmup。
- OOM、失败格与异常结果保留原始错误证据，不允许删掉后只展示成功样本。

## 结果落盘约定

JSONL/CSV 是结果事实源，Markdown 由脚本从中生成。多进程运行沿用
`benchmarks/protocol.py` 的约定：子进程只往 stdout 打一行带固定前缀的 JSON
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
