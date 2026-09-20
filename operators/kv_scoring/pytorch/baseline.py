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
    # 分子分母同除 max(K_absmax, V_absmax)，避免极小 K 或极大 V 导致中间量溢出。
    # 结果与跨层累加均饱和到 FP32 上限，分数页不能留下 Inf。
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
