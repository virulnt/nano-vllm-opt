import torch


def rejection_verify(draft_tokens: list[int], probs: torch.Tensor, sampler) -> list[int]:
    """确定性 drafter（q 为 x 处点质量，q(x)=1）下的 speculative sampling：
    - 接受 draft_tokens[i] 的概率 = min(1, probs[i, x])
    - 首次拒绝：从残差 normalize(relu(probs[i] - onehot(x))) 重采样一个纠正 token 并停止
    - 全部接受：从 probs[-1] 采一个 bonus token
    返回接受 token 列表，长度 [1, d+1]。d==0 时返回 [sample(probs[0])]。
    """
    d = len(draft_tokens)
    accepted: list[int] = []
    for i in range(d):
        x = draft_tokens[i]
        p_x = float(probs[i, x])
        if float(torch.rand(())) < min(1.0, p_x):
            accepted.append(x)
            continue
        # 残差重采样：relu(p - onehot(x)) 归一化 = 去掉 x 后重归一
        residual = probs[i].clone()
        residual[x] = 0.0
        residual.clamp_(min=0.0)
        total = float(residual.sum())
        if total <= 0.0:
            # 退化：p 几乎是 x 的点质量（数值边界），取除 x 外 argmax
            token = int(residual.argmax())
        else:
            token = int(sampler.sample((residual / total).unsqueeze(0))[0])
        accepted.append(token)
        return accepted
    # 全部 draft 接受（含 d==0）：bonus / 单步 decode
    bonus = int(sampler.sample(probs[d].unsqueeze(0))[0])
    accepted.append(bonus)
    return accepted
