---
type: 投机解码
title: N-gram 投机解码与 EAGLE-3 Stage A 边界
description: 描述当前可用的 N-gram 提案与拒绝采样，并明确 EAGLE-3 仅有独立 Stage A、未接入调度器。
tags: [engine, speculative, ngram, eagle3]
---

# N-gram 投机解码与 EAGLE-3 Stage A 边界

## 已接入：N-gram

`Scheduler` 在 `speculative=True` 时创建 `NgramProposer` 和有界 `SharedNgramCorpus`。每个 decode sequence 先在自身历史找最长、最近的重复后缀；无命中才查跨请求语料。draft 被 `Sequence.stage_drafts()` 暂存，若块不够立即 `drop_drafts()`，回到普通单 token decode。

模型验证使用 `rejection_verify(draft_tokens, probs, sampler)`：`probs` 的 shape 是 `[d+1,vocab]`。每个 draft token 以 `min(1,p[x])` 接受；首次拒绝从去掉 draft token 后的残差分布重采样并停止；全部接受则从最后一行取 bonus token。返回长度在 `[1,d+1]`。`postprocess_speculative()` 只将接受 token 写入逻辑序列和 KV 进度，再把提交历史录入 corpus。

draft 生命周期是严格三段：`stage_drafts()` 把候选附到临时逻辑尾部并记录 `draft_tokens`；空间不足时 `drop_drafts()` 删除这段尾部、恢复 `num_tokens/last_token`；验证后 `commit_verified(accepted)` 先删除整段 draft，再只追加 accepted，因此未验证 token 永不进入最终历史。`postprocess_speculative()` 只以 `len(accepted)` 推进 `num_cached_tokens`。它逐 token 检查 accepted：命中 EOS（且不忽略）或 `max_tokens` 时立刻截断该区间、设 FINISHED、释放 block；随后才记录未结束 sequence 的 corpus。

`SharedNgramCorpus` 为 `OrderedDict[context,continuation]`，最多 `ngram_corpus_max_entries`，在尾部窗口记录以限制长期复杂度；同 key 重写会移动到最新写入端，容量满时 `popitem(last=False)` 淘汰最早写入项，查找长 context 优先。投机与 INT8 KV 驱逐互斥，且 `temperature=0` 显式拒绝。

## EAGLE-3：明确未接入

`myvllm/models/eagle3.py` 提供独立 draft model、`prime()` 持久历史 KV 与 `forward_chain()` 的局部未来 KV 链，且 checkpoint 会校验 hidden/head 配置和 state dict。Qwen3 可暴露 `[seq,3*hidden_size]` 特征，但该特征与 W8A8 fusion 互斥。

这不是可服务投机方法：当 `speculative_method="eagle3"` 且 `speculative=True` 时，`Scheduler` 立即抛 `NotImplementedError`，不会退回 N-gram。不要把 Stage A 模型探针、EAGLE/SGLang 的参考行为或配置校验描述为引擎已经支持 EAGLE-3。

```bash
uv run pytest tests/speculative/test_ngram_proposer.py tests/speculative/test_ngram_corpus.py tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_model.py -q
SPEC_TEST_MODEL=/path/to/model uv run pytest tests/speculative/e2e/test_speculative.py -q
```