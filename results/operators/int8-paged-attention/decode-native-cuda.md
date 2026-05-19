# 原生 CUDA 融合 INT8 decode 相对 Triton 与物化基线的延迟对照（block=16）

> 对应 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`
> §3.6（T9/T10/T11）与 §9.1（decode 微基准四档对照）。
> 环境：RTX 4070 SUPER 12GB，CUDA 12.8，driver 610.57.04，torch 2.10.0+cu128，
> triton 3.6.0，commit `6bf3afd4`（工作区含未提交改动
> `benchmarks/kv_decode_kernel_bench.py`，即本次新增的 `--include-cuda` 与
> `--block-size` 开关本身）。全程 eager，`kvcache_block_size=16`。
> 复现命令：
> `.venv/bin/python -m benchmarks.kv_decode_kernel_bench --include-cuda --block-size 16 --json data/kv_decode_kernel_bench_cuda_block16.json`

## 一、结论

1. **原生 CUDA decode（T9 单核 + T10/T11 split-K）在 batch=1 时全线慢于 Triton
   融合核**，单核对单核（丁单 / 丙单）慢 1.6～2.3×；这是 v1 设计的预期结果——
   §3.6.3 明确写了"v1 不追 Triton 的延迟，只要求数值正确、可 CUDA graph
   捕获、访存效率可解释"，SIMT warp-per-token 映射对 M=1 的单请求解码没有
   针对性优化。
2. **batch≥8 时原生 CUDA 反而快于 Triton**，且随 batch 增大优势扩大：
   batch=8 时丁/丙 GB/s 比值 0.66～1.22×（部分格 CUDA 更快），batch=16/32 时
   CUDA 稳定快 28～34%（比值 0.65～0.72×）。这一点在设计阶段未被预测，值得
   在结论里明确标注为"意外的正面发现"，而不是事先设计好的优化目标。
3. **batch=1 长上下文（32K）是 CUDA 最差的格**（丁/丙 2.33×），且这一格的
   split-K（丁auto）相对单核（丁单）只带来约 2× 加速（3.479 vs 6.914ms），
   同一格 Triton 的 auto/单 比值是 0.57×（更好）——说明 CUDA 的 split-K
   归并两阶段（T10+T11，各自独立 kernel launch）在极端小 batch、长上下文下
   的固定开销占比更高，是后续若要继续优化的第一个可疑点，本轮不深挖。
4. 乙档（物化再解码）在全部格里都比甲档（原生 FP16）慢，且随 batch/context
   增大差距拉开（batch=32/ctx=8192 时乙比甲慢 64%）——复核了 INT8 KV 融合
   核存在的意义：不融合的话，先物化再解码比原精度更慢，不是免费的。

## 二、覆盖范围与判读边界

- 只测 decode kernel 本身的延迟与显存占用，不是端到端 TTFT/TPOT——§9.2 的
  端到端矩阵未在本次测量（见"未覆盖"）。
- `丁/丙` 列比较的是两条消费端实现（Triton vs 原生 CUDA）各自的**单核**
  实现，不含 split-K 路由差异，避免把两套不同的 split 启发式混进对比。
- 每格数字只在**同一批次**内可比（本报告自身），不得与
  `tile-search.md`（block=16 但测的是 prefill）或历史 block=256 数字拼表。

## 三、方法

- GQA 形状取 Qwen3-4B：`num_q_heads=32, num_kv_heads=8, head_dim=128`。
- `block_size=16`：原生 CUDA v1 冻结工作点的硬约束（`head_dim=128 /
  num_q_heads=32 / num_kv_heads=8 / block_size=16`，四者任一不满足即在
  host 侧 `TORCH_CHECK` 显式拒绝），本次全程使用该值，与项目当前默认一致。
- 四档定义：
  - 甲 `paged_decode_triton`：FP16 分页 KV 原始成本，收益的分母；
  - 乙 `materialize_paged_quantized_kv` + 甲：先把 8-bit KV 物化成 FP16
    再解码，"不写融合核时任何人都会写的实现"；
  - 丙 `paged_decode_quantized`（Triton）：消费端融合，tile 内反量化直接
    参与 QK/PV；
  - 丁 `paged_decode_quantized_cuda[_auto]`（原生 CUDA，T9/T10/T11）：同上
    语义的 SIMT 实现。
- 丙、丁各自拆单核与显式 `num_splits=auto`（复用同一 heuristic
  `auto_quantized_decode_num_splits`）两行，避免把 split-K 的 workspace/
  归并成本与 dispatch crossover 藏进一个数字。
- context ∈ {2048, 4096, 8192, 16384, 32768}，batch ∈ {1, 4, 8, 16, 32}，
  按 `batch × context ≤ 262144` token 过滤（12GB 卡上四档同时驻留显存的
  上限），故 batch=16/ctx=32768 与 batch=32/ctx≥16384 未测（非 OOM，是主动
  跳过，避免整轮崩溃）。
- 每格 `iters` 在 `batch*context ≤ 262144` 时取 50、否则取 20，warmup 5 次；
  `torch.cuda.Event` 计时。带宽口径见 `benchmarks/bandwidth.py`
  （甲读 FP16 payload；丙/丁读 8-bit payload+FP32 缩放页；乙读 8-bit+缩放页、
  写 FP16、再读 FP16，临时张量一写一读全计）。
- 完整数据在 `data/kv_decode_kernel_bench_cuda_block16.json`，运行环境记在
  同目录 `.manifest.json`（`git_revision=6bf3afd4`，`official=true`）。

## 四、结果（节选，完整表见复现命令的终端输出或 JSON）

延迟（ms），batch=1（原生 CUDA 最不利的场景）：

| ctx | 甲(FP16) | 乙(物化) | 丙单(Triton) | 丙auto | 丁单(CUDA) | 丁auto | 丁单/丙单 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 2048 | 0.140 | 0.154 | 0.169 | 0.107 | 0.276 | 0.142 | 1.63× |
| 8192 | 0.552 | 0.609 | 0.603 | 0.373 | 0.994 | 0.503 | 1.65× |
| 32768 | 2.530 | 2.988 | 2.970 | 1.696 | 6.914 | 3.479 | 2.33× |

延迟（ms），batch=16（原生 CUDA 反超 Triton 的场景）：

| ctx | 甲(FP16) | 乙(物化) | 丙单(Triton) | 丙auto | 丁单(CUDA) | 丁auto | 丁单/丙单 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 2048 | 0.718 | 1.117 | 0.730 | 0.732 | 0.484 | 0.485 | 0.66× |
| 8192 | 2.906 | 4.702 | 2.913 | 2.921 | 1.927 | 1.929 | 0.66× |
| 16384 | 6.003 | 9.666 | 5.934 | 5.935 | 3.858 | 3.869 | 0.65× |

delta 交叉点：batch=4 时丁/丙 比值在 1.10～1.82× 之间（仍慢于 Triton，但差距
比 batch=1 收窄）；batch=8 起在长 context（≥4096）出现 CUDA 反超（比值
< 1.0），batch=16/32 全线反超。完整 23 格数据见 JSON。

## 五、正确性前置证据

本报告只测延迟，不重复正确性判据——数值正确性已由
`tests/kernels/test_paged_decode_quantized_cuda.py`（66 用例，ctx∈{1,15,...,
8192}、splits∈{2,4,8}、CUDA graph capture/replay）与
`tests/engine/kv_cache/test_backend_capability_matrix.py` 独立覆盖，且已验证
真实 Qwen3-4B 端到端生成在 `attention_backend="cuda"` 与 `"triton"` 下逐 token
相同（见 T8/T9/T10/T11 commit 描述）。本报告的延迟数字与正确性判据来自不同
运行，两者结论不互相替代。

## 六、局限与未覆盖

- **未覆盖 §9.2 端到端矩阵**：TTFT、ITL/TPOT、tokens/s、request 吞吐、峰值
  显存、KV 容量，以及 eager/graph 两态、context×并发的完整矩阵——这是
  一个独立量级的测量任务（数十次真实模型 serving 运行），本报告不包含。
- **未做 profile 归因**：本报告只有延迟与理论带宽百分比，寄存器数/占用率/
  L2 命中率/warp stall 分布等 profile 指标已在 T9 commit 描述中用 Nsight
  Compute 单独测过一个代表性 case（batch=16, ctx=4096），未在本报告的
  完整矩阵上逐格重跑。
- **未探究 batch≥8 反超的具体机制**：观察到的现象（SIMT warp 映射在大
  batch 下反而占优）没有做进一步的 profile 归因（是 occupancy、L2 复用还是
  kernel launch 开销分摊），是可信的实测结果，但"为什么"没有证据支持，
  不在此处推测。
- **未测 FP8**：原生 CUDA v1 不支持 FP8 payload（`--include-cuda` 显式要求
  `--payload-dtype int8`），本报告不含 FP8 对照。
- **不与历史数字拼表**：`archive/block256/` 与本报告使用不同 block_size，
  数字不可比；`tile-search.md` 测的是 prefill 不是 decode。

## 七、复现命令

```bash
.venv/bin/python -m benchmarks.kv_decode_kernel_bench \
    --include-cuda --block-size 16 \
    --json data/kv_decode_kernel_bench_cuda_block16.json
```

不带 `--include-cuda` 时保持改动前的默认行为（`block_size=256`，只测甲乙丙
三档），用于与旧批次的三档结果对照。

## 八、产物

- `data/kv_decode_kernel_bench_cuda_block16.json`：23 格 × 6 个 tier 的完整
  延迟/带宽/显存原始数据。
- `data/kv_decode_kernel_bench_cuda_block16.manifest.json`：运行环境、
  commit（`6bf3afd4`）、脏文件列表、seed=0、warmup=5、repeats=50、
  完整命令行。
