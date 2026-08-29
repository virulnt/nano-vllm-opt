"""驱逐分数页的后端中立契约，不依赖引擎或 kernel 实现。"""

import torch

# 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的分母下限。
SCORE_EPS = 1e-6


def validate_score_sum(
    score_sum: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    device: torch.device,
    layer_id: int,
) -> None:
    """校验分数页 layout：连续 FP32 ``payload.shape[:-1]``，与输入同 device，并要求非负 int layer_id。

    Raises:
        TypeError: dtype 不是 float32。
        ValueError: shape、连续性、device 或 layer_id 不满足契约。
    """
    if score_sum.dtype != torch.float32:
        raise TypeError("score_sum 必须为 float32")
    if tuple(score_sum.shape) != tuple(k_cache.shape[:-1]) or not score_sum.is_contiguous():
        raise ValueError("score_sum 必须为连续 [num_blocks, block_size, kv_heads]")
    if score_sum.device != device:
        raise ValueError("score_sum 必须与输入位于同一 device")
    if type(layer_id) is not int or layer_id < 0:
        raise ValueError("启用 score_sum 时 layer_id 必须是非负 int")


__all__ = ["SCORE_EPS", "validate_score_sum"]
