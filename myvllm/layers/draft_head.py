"""仅用于 MTP 提议的输出头，不修改目标模型或量化产物。"""

import torch
import torch.nn.functional as F

from operators.gemm.fp8.cute import fp8_gemm, fp8_gemm_argmax
from operators.quant.cuda import fp8_quant_per_token


class DraftLMHead:
    @torch.inference_mode()
    def __init__(
        self, weight: torch.Tensor, token_ids: torch.Tensor | None, *,
        quantization: str, backend: str = "separate",
    ) -> None:
        if backend not in ("separate", "cute_fused"):
            raise ValueError(f"不支持的 draft head backend：{backend!r}")
        if backend == "cute_fused" and (quantization != "fp8" or weight.dtype != torch.bfloat16):
            raise ValueError("cute_fused draft head 要求 BF16 原权重和 FP8 量化")
        self.backend = backend
        self.token_ids = token_ids
        self.vocab_size = weight.size(0) if token_ids is None else token_ids.numel()
        self.dtype = weight.dtype
        self.weight_scale = None
        if quantization == "unquantized":
            self.weight = weight if token_ids is None else weight.index_select(0, token_ids)
            return
        if quantization != "fp8":
            raise ValueError(f"不支持的 draft head 量化模式：{quantization!r}")

        # CuTe 要求 N 按 8 对齐。补齐行不能参与 argmax（有效 logits 可能全为负）。
        padded_size = (self.vocab_size + 7) // 8 * 8
        self.weight = torch.empty((padded_size, weight.size(1)), dtype=torch.float8_e4m3fn, device=weight.device)
        self.weight_scale = torch.empty(padded_size, dtype=torch.float32, device=weight.device)
        # 分批校验 + gather/量化，不物化整份原精度子词表；有限值检查只在启动时同步一次。
        finite = torch.ones((), dtype=torch.bool, device=weight.device)
        for start in range(0, self.vocab_size, 4096):
            end = min(start + 4096, self.vocab_size)
            rows = weight[start:end] if token_ids is None else weight.index_select(0, token_ids[start:end])
            finite.logical_and_(torch.isfinite(rows).all())
            quantized, scale = fp8_quant_per_token(rows)
            self.weight[start:end].copy_(quantized)
            self.weight_scale[start:end].copy_(scale)
        if not finite.item():
            raise ValueError("FP8 draft head 权重含有 NaN 或 Inf")
        self.weight[self.vocab_size:].zero_()
        self.weight_scale[self.vocab_size:].fill_(1)

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.weight_scale is None:
            return F.linear(hidden, self.weight)
        payload, scale = fp8_quant_per_token(hidden)
        logits = fp8_gemm(payload, self.weight, scale, self.weight_scale, out_dtype=hidden.dtype)
        return logits[:, :self.vocab_size]

    def argmax(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.backend == "cute_fused":
            if hidden.dtype != torch.bfloat16:
                raise ValueError("cute_fused draft head 要求 BF16 hidden")
            payload, scale = fp8_quant_per_token(hidden)
            ids = fp8_gemm_argmax(payload, self.weight, scale, self.weight_scale, valid_n=self.vocab_size)
        else:
            ids = self._logits(hidden).argmax(dim=-1)
        return ids if self.token_ids is None else self.token_ids[ids]

    @torch.inference_mode()
    def warmup(self, max_rows: int) -> None:
        if max_rows < 1:
            raise ValueError("draft warmup 至少需要一行")
        peak_rows = max_rows
        if self.backend == "cute_fused":
            from operators.gemm.fp8.cute.argmax import warmup_fp8_gemm_argmax

            peak_rows = warmup_fp8_gemm_argmax(self.weight, max_rows)
        # Draft 在验证 graph 外执行；用真实路径预跑临时空间最大的候选批，供 KV 定容采样。
        hidden = torch.zeros((peak_rows, self.weight.size(1)), dtype=self.dtype, device=self.weight.device)
        self.argmax(hidden)
