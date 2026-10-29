"""GDN Prefill log-gate / beta producer；不读写递归状态池。"""

import cuda.bindings.driver as cuda
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute

from operators.common.cute_support import launch

_THREADS = 128


@cute.kernel
def _gdn_prefill_gate(
    ba: cute.Pointer,
    a_log: cute.Pointer,
    dt_bias: cute.Pointer,
    gate: cute.Pointer,
    beta: cute.Pointer,
    tokens: Int32,
    heads: Int32,
    stride: Int64,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    element = Int64(block) * _THREADS + thread
    if element < Int64(tokens) * heads:
        row, head = element // heads, element % heads
        packed = cute.make_tensor(ba + row * stride, (2 * heads,))
        bias = cute.make_tensor(dt_bias, (heads,))
        log_a = cute.make_tensor(a_log, (heads,))
        out_g = cute.make_tensor(gate, (Int64(tokens) * heads,))
        out_b = cute.make_tensor(beta, (Int64(tokens) * heads,))

        b = Float32(packed[head])
        a = Float32(packed[heads + head]) + Float32(bias[head])
        # Torch softplus(beta=1, threshold=20) 的线性区间，避免大正值 exp 溢出。
        softplus = a
        if a <= 20.0:
            softplus = cute.math.log1p(cute.math.exp(a))
        out_g[element] = -cute.math.exp(log_a[head]) * softplus
        # 主线 sigmoid 先写 BF16，再由 FlashInfer wrapper 扩为 FP32。
        out_b[element] = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-b))))


@cute.jit
def _launch_prefill_gate(
    ba: cute.Pointer,
    a_log: cute.Pointer,
    dt_bias: cute.Pointer,
    gate: cute.Pointer,
    beta: cute.Pointer,
    tokens: Int32,
    heads: Int32,
    stride: Int64,
    stream: cuda.CUstream,
):
    _gdn_prefill_gate(ba, a_log, dt_bias, gate, beta, tokens, heads, stride).launch(
        grid=(cute.ceil_div(tokens * heads, _THREADS), 1, 1), block=(_THREADS, 1, 1), stream=stream,
    )


def prefill_gate_beta(
    ba: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [T, 2*HV] 的 [b|a] 投影 → 连续 FP32 log-gate、beta（均为 [1,T,HV]）。

    BA 行允许有 padding。A_log 必须为 FP32，dt_bias 可为 BF16 或 FP32。
    """
    if not ba.is_cuda or ba.device != a_log.device or ba.device != dt_bias.device:
        raise ValueError("GDN gate/beta 输入必须在同一 CUDA 设备")
    if ba.ndim != 2 or ba.dtype != torch.bfloat16 or ba.stride(1) != 1:
        raise ValueError("BA 必须是末维连续的 BF16 [T,2*HV]")
    tokens, width = ba.shape
    heads = width // 2
    if width != 2 * heads or heads == 0 or ba.stride(0) < width or tokens * heads >= 2**31:
        raise ValueError("BA 行宽必须为正偶数、行不重叠且输出元素数小于 2**31")
    if a_log.shape != (heads,) or a_log.dtype != torch.float32 or not a_log.is_contiguous():
        raise ValueError("A_log 必须是连续 FP32 [HV]")
    if dt_bias.shape != (heads,) or dt_bias.dtype not in (torch.bfloat16, torch.float32) or not dt_bias.is_contiguous():
        raise ValueError("dt_bias 必须是连续 BF16/FP32 [HV]")
    gate = torch.empty((1, tokens, heads), dtype=torch.float32, device=ba.device)
    beta = torch.empty_like(gate)
    if tokens:
        bias_type = BFloat16 if dt_bias.dtype == torch.bfloat16 else Float32
        launch(
            _launch_prefill_gate, (ba, a_log, dt_bias, gate, beta), (BFloat16, Float32, bias_type, Float32, Float32),
            (Int32(1), Int32(1), Int64(2)),
            tokens, heads, ba.stride(0),
        )
    return gate, beta
