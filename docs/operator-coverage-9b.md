# Qwen3.5-9B 算子覆盖审计（RTX 5090 / MTP）

范围：仓库 `main` 的 text-only Qwen3.5-9B 执行路径；本分支额外加入独立的 MTP Draft LM Head FP8。此清单是源码审计，不是 Kernel Profile，也不代表未自研的后端低效。

## 计算/数据流

```text
Embedding (torch)
  └─ 32 × decoder layers
       ├─ RMSNorm + A8 (CUDA fused，W8A8 路径)
       ├─ GDN (24 layers)
       │    ├─ in-proj: CuTe FP8 GEMM
       │    ├─ Prefill: CUDA causal conv → Torch gate/beta → FlashInfer chunk recurrence
       │    └─ Decode: CUDA fused causal conv + recurrence + norm + A8
       ├─ Full Attention (8 layers)
       │    ├─ Q/K norm + RoPE: Decode CUDA fused / Prefill Torch
       │    ├─ KV store: CUDA, FP8 per-token/head
       │    └─ Attention: FlashInfer
       ├─ Attention/GDN output projection: CuTe FP8 GEMM
       └─ Post norm + MLP: CUDA norm/activation quant + CuTe FP8 GEMM
  └─ Final RMSNorm (Torch BF16)
       ├─ Target LM Head (BF16 F.linear, unchanged)
       │    └─ Target Sampling / MTP Verification
       └─ MTP draft layer (BF16)
            └─ K × [Draft LM Head (FP8 by default, BF16 optional) → Argmax]
```

MTP 验证对 GDN 逐位置使用 CUDA multi kernel；Target Verify Graph 已存在。Draft 执行仍有 eager 递推与元数据规划。

## 覆盖和候选

| 阶段 | 当前实际路径 | 是否应继续自研优化 | 依据/风险 |
| --- | --- | --- | --- |
| Embedding | `F.embedding` | P3：暂不做 | 通常只是 indexed gather，先检查真实耗时 |
| Decoder RMSNorm + activation quant | CUDA fused（量化主线） | 已覆盖 | `operators/quant/cuda/` |
| Attention/GDN/MLP GEMM | CuTe FP8 W8A8 | 已覆盖，继续微基准 | `operators/gemm/fp8/cute/` |
| Attention Q/K RMSNorm + RoPE | Decode fused；Prefill 分开做 | P2：Profile prefill | `models/qwen3_5.py::_forward_projected` |
| Paged Attention / FP8 KV | FlashInfer + CUDA KV store | 已有成熟后端 | 优先跑 benchmark，不重复造轮子 |
| GDN Prefill conv | 自研 CUDA | 已覆盖 | `causal_conv_prefill.cu` |
| GDN Prefill beta/gate | `sigmoid / exp / softplus` Torch 算子链 | P2：只在 TTFT Profile 显著时融合 | `models/qwen3_5.py::_forward_projected` |
| GDN Prefill recurrence | FlashInfer `chunk_gated_delta_rule` | 已接入成熟后端 | 长序列和 checkpoint 导出单独量 |
| GDN Decode | CUDA fused core | 已覆盖 | `gdn_decode_core.cu` |
| MTP Verify | multi-position CUDA GDN + FlashInfer；已有 Verify Graph | P1：测 Verify 的空闲/调度开销 | `engine/spec_graph.py` |
| MLP SiLU×gate + FP8 | CUDA fused | 已覆盖 | `operators/quant/cuda/` |
| Final RMSNorm | `Qwen3_5RMSNorm.forward` 的 Torch 算子链 | P2：保持 BF16，只考虑 fused norm | Target logits 精度保持不变 |
| **Target LM Head** | **BF16 `F.linear`** | **保持 BF16，不量化** | 主模型质量基线；只做 profile |
| **Draft LM Head** | **默认 FP8 / 可选 BF16** | **P0：microbenchmark + acceptance + end-to-end** | `engine/draft_lm_head.py` |
| MTP draft layer | 单层 BF16 transformer + `fc` | P1：看单步时延，再决定是否优化 | 先避免改变 Draft Layer 的精度 |
| Draft Argmax | 全词表 GEMM logits 后 `argmax` | P1：评估 tile-local max 融合 | 可能减少 Logits 中间物化 |
| Target sampling / rejection | Torch softmax/top-k/top-p/sort 和 `@torch.compile` | P1：非 Greedy 批单独量 | 非 Greedy 路径可能受词表排序和概率张量开销影响 |
| MTP Draft 主机循环 | eager + attention metadata + GPU→CPU 转换 | P1：逐项测延迟，必要时建 Draft Graph | `engine/model_runner.py::_propose` |

## Draft Head 精度契约

- `draft_lm_head_dtype="fp8"`（默认）：从 **Target BF16 LM Head** 构造 Draft 独立的 per-output-channel E4M3 权重及 FP32 scale；每步对 hidden 执行 per-token FP8 量化，再调用现有 CuTe FP8 W8A8 GEMM 和 argmax。不会改变 Target Head。
- `draft_lm_head_dtype="bf16"`：保留 `F.linear + argmax`，完整词表直接共享 Target Head 的权重；子集模式复制相应 BF16 行。
- `mtp_draft_vocab` 可选：先按 ID 选出高频词表，再构造 BF16 或 FP8 Draft Head；**仅改变 Draft 提案，不改变 Target 验证词表**。
- FP8 独立权重会增加显存占用；在 KV/GDN memory plan 前分配。全词表 248320×4096 FP8 payload 约 0.95 GiB，另有一组 FP32 scale；Target BF16 权重仍需驻留。
- FP8 可能改变 Draft Argmax 和 Acceptance Length，不保证逐 token 与 BF16 Draft 相同。Target 概率和最终接受/拒绝过程不变。
- Draft 的 FP8 Kernel 可处理 full-vocab 和 subset 的 N；当前还未针对这些形状单独测量或调优。小 M 档预热 1–16 行；更大 Batch 首次调用可能编译，需在正式压测前预热。

## 实验顺序（不混入其他变量）

1. `--draft-head-dtype bf16`：MTP `k=2/4`，C=1/8/16，记录 draft/verify 时间、平均接受长度、总 output tok/s。
2. `--draft-head-dtype fp8`：保持同 Prompt、Sampling Params、模型权重、KV/GDN 方案，仅切换 Draft Head。
3. 各精度再分别测试 full vocabulary / 8192 / 16384 / 32768 子集；子集会影响接受率，不应把它当成精度相同的纯 Kernel A/B。
4. 微基准：`python -m benchmark.draft_lm_head_bench --batch-sizes 1 8 16`，子集加 `--subset 16384`。它只测 Head+Argmax，不测 MTP。
5. 只有 Profile 显示 Draft Head/Argmax 是主要瓶颈时，再做 tile tuning 或 fused argmax。对于 C=8/16 必须比较各优化后的端到端输出吞吐与 SLO。

### 验证边界

- Target BF16 生成/Verification 的 logits 和输出路径不能因 Draft Head 切换而改变。
- BF16 Draft 的 full/subset greedy 结果必须与原实现一致；FP8 只承诺数值有限、Token ID 合法及概率分布正确性通过 Target Verification。
- 本审计及代码提交不代表已经在 RTX 5090 上跑过完整 Benchmark；微基准与真实工作负载仍需实际执行。
