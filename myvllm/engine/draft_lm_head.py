"""MTP Draft LM Head: BF16 reference or independent per-channel FP8 W8A8 copy.

The target model's LM Head is never modified. Draft-only quantization is performed
once, before KV/GDN memory planning; the optional draft vocabulary subset is
selected before quantization to avoid allocating a full-vocabulary FP8 copy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from myvllm.layers.quant import fp8_quant_per_token

_FP8_E4M3_MAX = 448.0
_QUANT_CHUNK_ROWS = 1024


class DraftLMHead:
    """Argmax-only MTP head; output ids always use the original vocabulary."""

    @torch.no_grad()
    def __init__(
        self,
        target_weight: torch.Tensor,
        *,
        dtype: str = "fp8",
        vocab_ids: torch.Tensor | None = None,
    ) -> None:
        if dtype not in ("fp8", "bf16"):
            raise ValueError(f"draft LM Head dtype must be 'fp8' or 'bf16', got {dtype!r}")
        if target_weight.ndim != 2 or target_weight.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError("draft LM Head requires a [vocab, hidden] BF16/FP16 target weight")
        if vocab_ids is not None:
            if vocab_ids.ndim != 1 or vocab_ids.dtype != torch.int64 or vocab_ids.device != target_weight.device:
                raise ValueError("vocab_ids must be a 1D CUDA/device-matched int64 tensor")
            if vocab_ids.numel() == 0:
                raise ValueError("draft vocabulary subset cannot be empty")
        self.dtype = dtype
        self.vocab_ids = vocab_ids
        self.weight_scale: torch.Tensor | None = None
        vocab_size = target_weight.shape[0] if vocab_ids is None else vocab_ids.numel()
        hidden_size = target_weight.shape[1]

        if dtype == "bf16":
            # Full-vocabulary BF16 mode shares the target weight; subset mode
            # preserves the existing selected-row BF16 copy behavior.
            self.weight = (
                target_weight
                if vocab_ids is None
                else target_weight.index_select(0, vocab_ids).contiguous()
            )
            return

        # The original BF16 target weights must remain resident for verification.
        # Quantize small row chunks to bound temporary FP32 allocations.
        weight = torch.empty((vocab_size, hidden_size), device=target_weight.device, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(vocab_size, device=target_weight.device, dtype=torch.float32)
        for start in range(0, vocab_size, _QUANT_CHUNK_ROWS):
            end = min(start + _QUANT_CHUNK_ROWS, vocab_size)
            chunk = (
                target_weight[start:end]
                if vocab_ids is None
                else target_weight.index_select(0, vocab_ids[start:end])
            ).float()
            amax = chunk.abs().amax(dim=-1)
            scales = torch.where(
                amax > 0,
                (amax / _FP8_E4M3_MAX).clamp_min(1e-8),
                torch.ones_like(amax),
            )
            weight[start:end].copy_((chunk / scales[:, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(weight.dtype))
            weight_scale[start:end].copy_(scales)
        self.weight = weight
        self.weight_scale = weight_scale

    @torch.no_grad()
    def argmax(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute draft token IDs without changing target logits or target weights."""
        if self.dtype == "bf16":
            logits = F.linear(hidden, self.weight)
        else:
            # Draft has small M; keep it separate from the target head.
            # The existing CuTe GEMM consumes E4M3 [M,K], E4M3 [N,K],
            # FP32 per-token and per-output-channel scales.
            from operators.gemm.fp8.cute import fp8_gemm

            x_q, x_scale = fp8_quant_per_token(hidden.contiguous())
            assert self.weight_scale is not None
            logits = fp8_gemm(x_q, self.weight, x_scale, self.weight_scale, out_dtype=hidden.dtype)
        indices = logits.argmax(dim=-1)
        return indices if self.vocab_ids is None else self.vocab_ids[indices]
