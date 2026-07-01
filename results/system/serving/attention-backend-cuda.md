# INT8 KV：attention_backend="cuda" 相对 "triton" 的端到端 serving 对照

> 对应 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md` §9.2
> （端到端 serving 矩阵）。环境：RTX 4070 SUPER 12GB，驱动 610.57.04，
> CUDA 12.8，torch 2.10.0+cu128，triton 3.6.0，commit `6bf3afd4`（工作区含
> 未提交改动，见各 manifest 的 `git_dirty_files`）。原精度权重
> `~/huggingface/Qwen3-4B`，`kvcache_dtype="int8"`，`enforce_eager=True`。
> 复现命令见「六、复现命令」。
>
> **能力状态更新（2026-08-19）：** 本报告的运行早于 INT8/FP8 correctness-first CUDA
> paged prefill。表中 concurrency 16/32 的 `NotImplementedError` 是 commit `6bf3afd4`
> 的历史观测，不再表示当前 backend 不支持该路径；本次没有重跑 serving，不能用它推断
> 新 kernel 的 TTFT、TPOT、吞吐、显存或质量。

## 一、历史结论

1. **concurrency∈{1,4,8} 下 cuda 与 triton 的 TTFT/TPOT/吞吐几乎相同**
   （吞吐差 ≤4%，TTFT/TPOT 差 ≤5%），符合预期：这个区间内调度器不需要
   chunked/分页 prefill，两个 backend 走的都是同一条 Triton `varlen_prefill_triton`
   新鲜 prefill + 各自的 decode 实现（cuda 是 T9 原生 CUDA 单核；本次
   context=512 未触发 split-K 阈值 `SPLIT_K_MIN_CONTEXT=2048`）。
2. **历史上 concurrency∈{16,32} 下 attention_backend="cuda" 在 warmup 阶段显式报错
   `NotImplementedError`**，不是静默降级或崩溃：当时该并发度需要
   分页/chunked prefill，而该能力尚未实现。**这一格仅是历史失败观测，
   不是当前能力边界，也没有任何新性能数字可替代它。**
3. 因而本报告只能说明：在当时不触发分页 prefill 的低并发、短上下文工作负载中，
   原生 CUDA decode 与 Triton 性能相当。INT8/FP8 CUDA paged prefill 后的端到端行为
   必须以新运行验证，不能从这里外推。

## 二、结果

| 并发 | backend | 状态 | TTFT p50 (ms) | TPOT 稳态 (ms) | 输出 tok/s | 峰值显存 (GB) |
|--:|---|---|--:|--:|--:|--:|
| 1  | triton | ok | 60.0  | 21.1 | 46.8  | 8.892 |
| 1  | cuda   | ok | 60.3  | 22.0 | 44.8  | 8.923 |
| 4  | triton | ok | 227.5 | 22.4 | 166.4 | 9.050 |
| 4  | cuda   | ok | 227.8 | 23.0 | 162.5 | 9.050 |
| 8  | triton | ok | 458.6 | 22.9 | 303.8 | 9.222 |
| 8  | cuda   | ok | 459.6 | 23.2 | 300.4 | 9.222 |
| 16 | triton | ok | 916.4 | 26.2 | 414.9 | 9.566 |
| 16 | cuda   | **warmup_failed: NotImplementedError（分页 prefill 未实现）** | — | — | — | — |
| 32 | triton | ok | 1088.1 | 26.6 | 460.1 | 9.697 |
| 32 | cuda   | **warmup_failed: NotImplementedError（分页 prefill 未实现）** | — | — | — | — |

cuda 相对 triton 在 concurrency∈{1,4,8} 的吞吐比：0.957×、0.977×、0.989×
（随并发增大差距缩小，均在测量噪声量级内，不构成"cuda 更慢"的结论——
单点 repeats=3，样本量不足以区分 <5% 的差异）。

## 三、方法

- 复用 `benchmarks/bench_serving.py`（Baseline→Diagnosis→Optimization→
  Attribution 叙事用的既有 serving 工具），本次新增 `--attention-backend`
  CLI 开关（T15，本轮交付），透传到 `LLM(..., attention_backend=...)`；
  `cuda` 只在 `engine_kwargs` 显式传入非默认值时才注入，不改变该工具
  既有调用（未传该参数）的行为。
- `prompt_tokens=512, output_tokens=128`：ctx=2048 在
  `gpu_memory_utilization=0.9` 默认预算下对 12GB 卡 OOM（见「五、局限」），
  换成 512 以获得跨全部并发档的完整数据，而不是只测出能跑的那几格。
- 每个并发格独立子进程构建引擎（`bench_serving.py` 既有设计，隔离显存
  状态与全局 process group），`warmup_runs=1, repeats=3`。
- `attention_backend="cuda"` 与 `"triton"` 两次运行使用**相同** synthetic
  workload（同 seed=0），只有 backend 不同，其余变量固定。

## 四、正确性前置证据

本报告只测端到端延迟/吞吐，不重复正确性判据。数值正确性已由
`tests/kernels/test_paged_decode_quantized_cuda.py`（66 用例）与
`tests/engine/kv_cache/test_backend_capability_matrix.py`（8×3 能力矩阵）
独立覆盖；`attention_backend="cuda"` 与 `"triton"` 在同一 prompt 上的贪心
生成 token 序列逐位相同已在 T8/T9/T10/T11/T13a 的实现验证中确认（真实
Qwen3-4B，短 prompt 与触发 split-K 的 2200-token 长 prompt 两种场景）。

## 五、局限与未覆盖

- **未覆盖 context ∈ {2K, 4K, 8K, 16K, 32K} 的完整矩阵**：`prompt_tokens=2048`
  在默认 `gpu_memory_utilization=0.9` 下对全部并发档 OOM（"Tried to allocate
  2.36 GiB...1.97 GiB is free"，权重 7755 MiB + 预算 712 MiB 已经很接近
  12GB 上限），需要专门调低 `gpu_memory_utilization` 或改用更小
  `max_num_batched_tokens` 才能在长上下文下跑通，本轮未做——按停止条件
  "性能结果违反物理常识或超理论上限时停下"的同类精神，这里是"确认到不了"
  而不是"没测到"，如实记录，不外推。
- **未覆盖 CUDA graph 态**（`--enforce-eager 0`）：`attention_backend="cuda"`
  的 decode 路径在 `tests/kernels/test_paged_decode_quantized_cuda.py` 里
  已验证 CUDA graph capture/replay 正确，但未在 `bench_serving.py` 的完整
  引擎 serving 场景下实测 graph 模式的端到端数字。
- **并发 16/32 的历史失败不是当前能力边界**：不得把这两格的空白误读成
  "cuda 在高并发下更慢"，也不得把后来的 kernel correctness 误读为这些格已经
  有性能数据；两者都需要新的 serving 运行。
- **样本量小**：repeats=3、单一 workload 分布（synthetic），不是覆盖真实
  产品流量模式的评测；1/4/8 并发的差异在噪声量级，不构成显著性结论。

## 六、复现命令

```bash
# triton
.venv/bin/python -m benchmarks.bench_serving \
    --model ~/huggingface/Qwen3-4B \
    --quantization none --kvcache-dtype int8 --attention-backend triton \
    --concurrency 1,4,8,16,32 --prompt-tokens 512 --output-tokens 128 \
    --enforce-eager 1 \
    --json data/serving-int8-triton-eager-ctx512.json

# cuda
.venv/bin/python -m benchmarks.bench_serving \
    --model ~/huggingface/Qwen3-4B \
    --quantization none --kvcache-dtype int8 --attention-backend cuda \
    --concurrency 1,4,8,16,32 --prompt-tokens 512 --output-tokens 128 \
    --enforce-eager 1 \
    --json data/serving-int8-cuda-eager-ctx512.json
```

## 七、产物

- `data/serving-int8-triton-eager-ctx512.json` / `.manifest.json`
- `data/serving-int8-cuda-eager-ctx512.json` / `.manifest.json`

两份 manifest 的 `git_revision` 均为 `6bf3afd4`，`git_dirty_files` 含本轮
新增/修改的 benchmark 与结果文件本身（预期中的自指，不是脏状态污染
被测代码）。
