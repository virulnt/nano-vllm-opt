"""带驱逐分数页的 INT8/FP8 per-token-head Triton 写入：分数在 ``operators.kv.triton`` 的融合写核内归约。
本模块只校验分数页并打开该核的 ``HAS_SCORE`` 分支，不复制量化或 scatter 逻辑。"""

import torch

from operators.kv.triton.store_per_token_head import _launch_quantize_and_scatter_per_token_head
from operators.kv_scoring.contracts import SCORE_EPS, validate_score_sum


def quantize_and_scatter_per_token_head_with_score(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """融合量化 K/V 写入 8-bit payload、缩放页，并把量化前范数比写入分数页。

    参数契约同 ``operators.kv.triton.quantize_and_scatter_per_token_head``；``score_sum`` 为连续 FP32
    ``payload.shape[:-1]`` 分数页，layer 0 覆盖、后续层累加。

    Raises:
        TypeError / ValueError: payload/scale 或分数页契约不满足。
    """
    validate_score_sum(score_sum, k_cache=k_cache, device=key.device, layer_id=layer_id)
    _launch_quantize_and_scatter_per_token_head(
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        score_sum=score_sum,
        score_eps=SCORE_EPS,
        layer_id=layer_id,
    )
