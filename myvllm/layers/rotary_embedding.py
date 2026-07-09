import math

import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """对最后一维的两个半区应用成对旋转，保持输入 shape 与 dtype。"""
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def _apply_llama3_scaling(inv_freq: torch.Tensor, rope_scaling: dict) -> torch.Tensor:
    """Llama 3.x 的 NTK-by-parts RoPE 频率缩放，与 HF LlamaRotaryEmbedding 一致。

    低频（长波长）分量整体除以 factor，高频分量保持不变，中间区间做平滑插值。
    Llama-3.2 未加这段缩放会导致位置编码与官方权重不匹配、生成质量下降。
    """
    factor = rope_scaling["factor"]
    low_freq_factor = rope_scaling["low_freq_factor"]
    high_freq_factor = rope_scaling["high_freq_factor"]
    old_context_len = rope_scaling["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
    is_medium = (wavelen <= low_freq_wavelen) & (wavelen >= high_freq_wavelen)
    return torch.where(is_medium, smoothed, inv_freq_llama)


class RotaryEmbedding(nn.Module):
    """预计算并按绝对 position 索引 RoPE cos/sin cache。"""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        if rotary_dim <= 0 or rotary_dim > head_size or rotary_dim % 2:
            raise ValueError(f"rotary_dim 必须是 (0, head_size] 内的偶数，实际 {rotary_dim}/{head_size}")
        self.rotary_dim = rotary_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        if rope_scaling and rope_scaling.get("rope_type") in ("llama3", "llama3.1"):
            inv_freq = _apply_llama3_scaling(inv_freq, rope_scaling)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query_rot, query_pass = query[..., : self.rotary_dim], query[..., self.rotary_dim :]
        key_rot, key_pass = key[..., : self.rotary_dim], key[..., self.rotary_dim :]
        query = torch.cat((apply_rotary_emb(query_rot, cos, sin), query_pass), dim=-1)
        key = torch.cat((apply_rotary_emb(key_rot, cos, sin), key_pass), dim=-1)
        return query, key


# rope_scaling 是 dict（不可 hash），无法直接用 functools.lru_cache，改用手写缓存。
# 缓存的意义：多层若参数相同则复用同一份 cos_sin_cache buffer，省显存。
_rope_cache: dict = {}


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    """按完整 RoPE 配置复用实例，使同构模型层共享 cos/sin cache。"""
    key = (
        head_size,
        rotary_dim,
        max_position,
        base,
        tuple(sorted(rope_scaling.items())) if rope_scaling else None,
    )
    if key not in _rope_cache:
        _rope_cache[key] = RotaryEmbedding(head_size, rotary_dim, max_position, base, rope_scaling)
    return _rope_cache[key]
