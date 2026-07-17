"""驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的独立 PyTorch oracle；不复用任何 store kernel 或其归约 helper。"""

import torch

from operators.kv_scoring.contracts import SCORE_EPS, validate_score_sum


def accumulate_scores(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """按物理 slot/head 写入量化前 K/V 的范数比：layer 0 覆盖，后续层只累加本轮贡献。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` 写入前的 FP16/BF16 K/V。
        slot_mapping: ``(tokens,)`` int32；-1 表示 padding，不写分数。
        k_cache: 只用来核对分数页 layout ``payload.shape[:-1]``，不读写。
        score_sum: 连续 FP32 ``(num_blocks, block_size, kv_heads)`` 分数页，原地修改。
        layer_id: 当前 attention 层号。
    """
    validate_score_sum(score_sum, k_cache=k_cache, device=k_cache.device, layer_id=layer_id)
    slots = slot_mapping.to(dtype=torch.long)
    valid = slots != -1
    if not bool(valid.any()):
        return
    key_f = key.float()
    value_f = value.float()
    finite = torch.isfinite(key_f).all(dim=-1) & torch.isfinite(value_f).all(dim=-1)

    def absmax_rms(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cleaned = torch.where(finite[..., None], vectors, torch.zeros_like(vectors))
        absmax = cleaned.abs().amax(dim=-1)
        divisor = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
        rms = (cleaned / divisor[..., None]).square().sum(dim=-1).sqrt()  # 恒 >= 1（absmax>0 时）
        return absmax, rms

    key_absmax, key_rms = absmax_rms(key_f)
    value_absmax, value_rms = absmax_rms(value_f)
    # ratio = value_norm/(key_norm+eps)，norm = absmax*rms。按 key_absmax 单边
    # 归一（(value_absmax/key_absmax)*rms 之比）在 key_absmax 极小时会把
    # value_absmax/key_absmax 和 eps/key_absmax 本身推出 fp32 值域，把一个
    # 真实有限值（如 key=1e-38, value=1.0，真值约 1.13e7）算成 inf——
    # 这是比 bf16 极值 NaN 更隐蔽的回归，同一 head_dim=128 实测触发。
    # 改为按两个 absmax 中较大者 m 归一：两个比值 absmax/m 都落在 [0,1]，
    # 不会反向放大。key_absmax==0（key 恒零）时 m=value_absmax，
    # key_absmax/m=0，与旧的 zero_key 分支代数等价，因此不再需要单独分支；
    # 真值超出 FP32 值域时饱和到 finfo.max：score 页是持久排序元数据，
    # 有限模型输入和跨层累加都不能把 inf 留给 eviction。
    m = torch.maximum(key_absmax, value_absmax)
    m_safe = torch.where(m > 0.0, m, torch.ones_like(m))
    key_ratio = key_absmax / m_safe
    value_ratio = value_absmax / m_safe
    scaled_ratio = (value_ratio * value_rms) / (key_ratio * key_rms + SCORE_EPS / m_safe)
    scaled_ratio = scaled_ratio.clamp_max(torch.finfo(torch.float32).max)
    ratio = torch.where(m > 0.0, scaled_ratio, torch.zeros_like(scaled_ratio))
    ratio = torch.where(finite, ratio, torch.zeros_like(ratio))
    flat_score = score_sum.view(-1, key.shape[1])
    valid_slots = slots[valid]
    if layer_id == 0:
        flat_score[valid_slots] = ratio[valid]
    else:
        flat_score.index_add_(0, valid_slots, ratio[valid])
        flat_score.clamp_max_(torch.finfo(torch.float32).max)
