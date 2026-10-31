"""投机解码的验证：对确定性 drafter（MTP 取 argmax）的提案做逐位置接受 / 拒绝。

MTP draft 一律取 argmax，提案分布是点质量；此时标准 speculative sampling 的接受概率
退化为 ``p(x)``，拒绝后从去掉 ``x`` 的目标分布重采样，输出分布与直接从目标模型采样一致。
"""

from itertools import accumulate

import torch


def greedy_verify_tokens(draft_tokens: list[int], target_tokens: list[int]) -> list[int]:
    """按已物化的逐位置 argmax token 验证确定性 draft。

    ``target_tokens`` 必须同时覆盖每个 draft 位置及全部接受后的 bonus 位置；调用方可以把
    整个 batch 的 argmax 一次性搬回 host 后逐行切片，避免每个位置的 ``int(tensor.argmax())`` 同步。
    """
    if len(target_tokens) != len(draft_tokens) + 1:
        raise ValueError(
            f"贪心验证需要 {len(draft_tokens) + 1} 个 target token，实际 {len(target_tokens)}"
        )
    for index, token in enumerate(draft_tokens):
        if token != target_tokens[index]:
            return [*draft_tokens[:index], target_tokens[index]]
    return [*draft_tokens, target_tokens[-1]]


def warmup_cute_rejection(device: torch.device, vocab: int) -> None:
    """形状为动态参数；用一条 bonus 行预热两个 kernel，不消费 RNG。"""
    from operators.sampling.vocab_sampling import rejection_sample

    i32 = {"dtype": torch.int32, "device": device}
    f32 = {"dtype": torch.float32, "device": device}
    noise = torch.ones((1, vocab), **f32)
    probs = torch.full_like(noise, 1.0 / vocab)
    rejection_sample(probs, torch.zeros(1, **i32), torch.tensor([0, 1], **i32), torch.zeros(1, **f32), noise)


def cute_batched_rejection_verify(draft_lists: list[list[int]], probs: torch.Tensor) -> list[list[int]]:
    """复用 Target 概率，GPU 只采每条序列的首拒绝或 bonus；一次回传深度和 token。"""
    from operators.sampling.vocab_sampling import rejection_sample

    rows, vocab = probs.shape
    cu_rows = list(accumulate((len(drafts) + 1 for drafts in draft_lists), initial=0))
    if rows != cu_rows[-1]:
        raise ValueError(f"probs 行数 {rows} 与 draft 位置总数 {cu_rows[-1]} 不一致")
    if not draft_lists:
        return []
    if any(not 0 <= token < vocab for drafts in draft_lists for token in drafts):
        raise ValueError("draft token id 超过目标词表范围")
    device = probs.device

    def device_indices(values):
        return torch.tensor(values, dtype=torch.int32, device="cpu", pin_memory=True).to(device, non_blocking=True)

    draft_ids = device_indices([token for drafts in draft_lists for token in (*drafts, 0)])
    cu = device_indices(cu_rows)
    uniforms = torch.rand(rows, dtype=torch.float32, device=device)
    # 每条序列只消费一行独立 Exp(1) 噪声；分布相同，不保证与 Torch 路径的 RNG 序列相同。
    noise = torch.empty((len(draft_lists), vocab), dtype=torch.float32, device=device).exponential_(1)
    counts, tokens = rejection_sample(probs, draft_ids, cu, uniforms, noise)
    accepted, replacement = torch.stack((counts.to(torch.int64), tokens)).tolist()
    return [
        [*drafts[:depth], token]
        for drafts, depth, token in zip(draft_lists, accepted, replacement, strict=True)
    ]


def batched_rejection_verify(draft_lists: list[list[int]], probs: torch.Tensor, sampler) -> list[list[int]]:
    """整批验证确定性 draft：接受判定与重采样都在 device 上完成，只回传一次 host。

    Args:
        draft_lists: 每条序列的 draft，长度 ``d_s`` 可为 0（prefill 末行或无 draft 的 decode 行）。
        probs: ``(sum(d_s + 1), vocab)``，按序列依次排列的目标分布（已做 temperature、过滤与
            presence penalty）；序列 s 的第 i 行对应其第 i 个待定位置。
        sampler: 提供 ``sample(probs)``；该采样对每行概率的正缩放不变，残差无需重归一。

    Returns:
        每条序列已接受的 token，长度在 ``[1, d_s + 1]``；分布等同逐行的确定性 draft 拒绝采样。
    """
    counts = [len(drafts) + 1 for drafts in draft_lists]
    if probs.size(0) != sum(counts):
        raise ValueError(f"probs 行数 {probs.size(0)} 与 draft 位置总数 {sum(counts)} 不一致")
    rows = probs.size(0)
    # 每行的 draft token；bonus 行没有 draft，填 0 并在接受判定里屏蔽。
    flat_drafts, is_draft = [], []
    for drafts in draft_lists:
        flat_drafts.extend([*drafts, 0])
        is_draft.extend([True] * len(drafts) + [False])
    draft_index = torch.tensor(flat_drafts, dtype=torch.int64, device=probs.device)
    draft_mask = torch.tensor(is_draft, dtype=torch.bool, device=probs.device)

    # 以 p(x) 接受 draft x；拒绝时从去掉 x 的目标分布采样（对点质量提案即 relu(p - onehot(x))）。
    draft_probs = probs.gather(1, draft_index.unsqueeze(1)).squeeze(1)
    accepted = (torch.rand(rows, device=probs.device) < draft_probs) & draft_mask
    residual = probs.scatter(1, draft_index.unsqueeze(1), 0.0)
    residual = torch.where(draft_mask.unsqueeze(1), residual, probs)
    # p(x)=1 的 draft 必然接受，其全零残差行的采样结果不会被读取。
    replacements = sampler.sample(residual)
    host = torch.stack([accepted.to(torch.int64), replacements]).tolist()

    results, offset = [], 0
    for drafts, count in zip(draft_lists, counts, strict=True):
        tokens = []
        for i in range(count):
            if i < len(drafts) and host[0][offset + i]:
                tokens.append(drafts[i])
                continue
            tokens.append(host[1][offset + i])
            break
        results.append(tokens)
        offset += count
    return results


