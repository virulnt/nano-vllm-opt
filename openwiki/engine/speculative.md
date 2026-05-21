---
type: 投机解码
title: N-gram 与 EAGLE-3 投机解码
description: 描述 N-gram 的调度器侧提案、EAGLE-3 的 worker 侧有状态提案、共享拒绝验证规则、draft KV 生命周期与当前正确性和性能证据边界。
tags: [engine, speculative, ngram, eagle3]
openwiki:
  roles: [architecture, workflow, testing]
  change_kinds: [lifecycle, scheduling, correctness]
  source_paths: [myvllm/engine/speculative.py, myvllm/engine/scheduler.py, myvllm/engine/model_runner.py, myvllm/engine/sequence.py, myvllm/models/eagle3.py, myvllm/config.py]
  symbols: [NgramProposer, SharedNgramCorpus, Eagle3Proposer, Eagle3SeqState, rejection_verify, ModelRunner.run_speculative]
  test_paths: [tests/speculative/test_rejection_verify.py, tests/speculative/test_eagle3_proposer.py, tests/engine/test_scheduler_spec.py, tests/speculative/e2e/test_speculative.py]
  invariants: [未验证 draft 永不进入最终 token 历史或持久 KV。, EAGLE-3 的 finish、abort 与 preempt 都必须显式释放 worker 侧状态。, 前缀缓存命中的 EAGLE-3 序列显式禁用投机，不使用缺失历史。, EAGLE-3 当前没有端到端性能收益证据。]
  validation_commands: [uv run pytest tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_proposer.py tests/engine/test_scheduler_spec.py -q]
---

# N-gram 与 EAGLE-3 投机解码

`Config.speculative=True` 启用投机验证，`speculative_method` 显式选择 `"ngram"` 或 `"eagle3"`。两者共享 `rejection_verify()`、`Sequence` 的 draft 提交协议和 `Scheduler.postprocess_speculative()`，但提案位置与状态所有权完全不同：N-gram 在调度器进程读取 token 历史；EAGLE-3 依赖目标模型融合特征和自己的持久 KV，只能在 worker 的 `ModelRunner.run_speculative()` 中生成。

## 两种提案路径

| 方法 | 提案所有者 | 持久状态 | 调度行为 | 当前边界 |
|---|---|---|---|---|
| N-gram | `Scheduler.schedule()` 中的 `NgramProposer` | 提案器无状态；`SharedNgramCorpus` 是有界 `OrderedDict` | 先查自身最长最近后缀，无命中再查共享语料；块不足则 `drop_drafts()`，本步退回单 token | CPU prompt lookup；共享语料只在 N-gram 模式存在 |
| EAGLE-3 | `ModelRunner.run_speculative()` 中的 `Eagle3Proposer` | `{seq_id: Eagle3SeqState}` 保存普通张量 KV、`fused_last`、`next_position` | scheduler 只用 `reserve_draft_slots(K)` 预留长度；worker 在目标前向前以真实 draft 覆盖 | TP=1；draft KV 不接 `BlockManager`；前缀命中序列禁用投机；没有性能结论 |

`Config` 在 `speculative_method="eagle3"` 时要求存在 `eagle3_model` 目录、checkpoint 与目标模型的 hidden/head 配置一致、`tensor_parallel_size==1`，并将空的 `eagle3_draft_kv_max_tokens` 规范为 `max_model_len`。超出该 token 上限时 `Eagle3Proposer.advance()` 显式报错，不做窗口截断。

## 一步运行与状态生命周期

```mermaid
sequenceDiagram
    participant Sch as Scheduler
    participant Eng as LLMEngine
    participant Run as ModelRunner
    participant Prop as Eagle3Proposer
    participant Target as Target Model
    Sch->>Sch: reserve_draft_slots
    Sch-->>Eng: seqs and dead_seq_ids
    Eng->>Run: run_speculative
    Run->>Prop: release dead states
    Run->>Prop: propose from fused and draft KV
    Prop-->>Run: real draft tokens
    Run->>Target: variable prefill verification
    Target-->>Run: logits and fused rows
    Run->>Run: rejection_verify
    Run->>Prop: advance accepted real prefix
    Run-->>Eng: accepted token lists
    Eng->>Sch: postprocess_speculative
```

图示为 EAGLE-3 decode；prefill 不提案，但 `run_speculative()` 会把每个真实 chunk 的融合特征交给 `advance()`，逐块建立 draft 历史。

EAGLE-3 的位置配对是硬契约：`fused[p]` 表示 target 处理绝对位置 `p` 后的 tap；draft 用 `(fused[p-1], token[p])` 在 RoPE 位置 `p` 预测 `token[p+1]`。因此位置 0 没有前一个 tap，draft KV 从位置 1 开始。`Eagle3SeqState.kv` 的 K/V 形状都是 `[L,num_kv_heads,head_dim]`；`fused_last` 是 `[1,3*hidden_size]`。保存 `fused_last` 时必须 clone，避免切片 view 长期引用整批大张量。

生命周期不允许依赖 GC：`Scheduler` 在 finish、`abort()`、`preempt()` 时将 `seq_id` 写入 `dead_seq_ids`；`LLMEngine.step()` 每步无条件 drain，并传给 worker 的 `release()`。preempt 后目标 KV 已释放且序列会重新 prefill，旧 draft KV 和绝对位置都失效；漏释放通常不会崩溃，而会以接受率静默下降的形式出现。该关系也连接到[引擎调度账本](../architecture/engine.md)。

前缀缓存命中时，被命中位置不会执行本次 target 前向，因而没有对应融合特征。当前实现由 `Scheduler` 设置 `Sequence.speculation_disabled=True`，该序列后续不预留 EAGLE-3 draft；这是显式能力降级，不会拿残缺历史继续投机。驱逐与所有投机模式仍由 `Config` 断言互斥，详见[分页 KV 生命周期](../architecture/kv-cache.md)。

## draft 提交与验证不变式

`Sequence.stage_drafts()` 或 `reserve_draft_slots()` 将临时区间附在逻辑尾部。EAGLE-3 的占位值不是提案，所以预留时不更新 `last_token`；`fill_draft_slots()` 必须在目标前向读取 `token_ids` 前用同长度真实 token 覆盖。验证后 `commit_verified()` 先删除整段临时区间，再追加 accepted，未验证 token 不会进入最终历史。

`rejection_verify(draft_tokens, probs, sampler, temperature)` 返回长度 `[1,d+1]`：

- `temperature==0`：逐行比较 target argmax；首次不一致时返回已匹配前缀加 target token；全部一致时附加最后一行 bonus。该分支保证投机与非投机贪心逐 token 相同。
- `temperature>0`：确定性 drafter 的 token `x` 以 `p(x)` 接受；首次拒绝后从去掉 `x` 的残差分布采样并停止；全部接受则从最后一行采 bonus。

EAGLE-3 的 `advance()` 只接收已确定的真实区间。decode 时仅将 accepted 所覆盖的融合特征前缀写入持久 KV；猜错位置产生的 tap 不能写入。`postprocess_speculative()` 再按 accepted 的真实长度推进目标 KV，并在 EOS/`max_tokens` 区间内截断。

## 证据边界

当前源码已经完成 EAGLE-3 worker 侧提案与引擎接线，不再是 Stage A-only。`results/system/speculative/report.md` 中“Stage B 未启动”是早期门禁报告的历史结论，不能覆盖当前代码；该报告只证明当时的 top-1 探针与 AngelSlim 对齐修正，不包含当前引擎性能。

现有证据包括 CPU 的配对、KV 上限、clone 与 release 生命周期测试，以及条件性 GPU e2e 的贪心输出逐 token 等价。尚未有 `results/` 支撑 EAGLE-3 接受长度、TTFT、TPOT、吞吐、W8A8/INT8 KV 组合或端到端加速，因此这些项目均是**未覆盖**，不能从接线完成外推性能。性能测量需遵循[三层性能分析](../profiling/benchmarks.md)，质量结论需遵循[质量门禁](../profiling/evaluation.md)。

## 变更配方与验证

- 改验证数学：从 `rejection_verify()` 开始，保留 temperature=0 的独立 reference 对拍和 temperature>0 的接受率测试。
- 改 EAGLE-3 状态：同时检查 `Eagle3Proposer.advance/propose/release`、`Scheduler.dead_seq_ids`、`LLMEngine.step()` drain 及 `ModelRunner.run_speculative()`；测试 fresh/continuing、空更新、finish/abort/preempt、上限超限和错误缺 state。
- 改调度槽位：同时检查 `Sequence.reserve_draft_slots/fill_draft_slots/drop_drafts/commit_verified`、块容量与 output delta；不要让占位 token 泄漏至 target 输入或用户输出。
- 改 checkpoint/tap/RoPE：从 `myvllm/models/eagle3.py`、`myvllm/models/qwen3.py:eagle3_tap_indices` 开始；训练 recipe 不同不能沿用当前 AngelSlim 假设。

```bash
# CPU：验证规则、状态配对/上限/release 与调度选择
uv run pytest tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_proposer.py tests/engine/test_scheduler_spec.py tests/speculative/test_eagle3_tap_indices.py -q

# 条件性 GPU/本地 checkpoint：用户消费面的贪心等价
EAGLE3_TARGET_MODEL=/path/to/target EAGLE3_DRAFT_MODEL=/path/to/draft \
  uv run pytest tests/speculative/e2e/test_speculative.py -q -k eagle3
```

只有修改性能主张时才进一步运行接受长度与 serving 实验并保存带 manifest 的 `results/`；普通生命周期改动不需要默认运行完整长评测。