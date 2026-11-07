"""GDN prefill 的 CuTe 门控与状态转置实现。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.utils import SmemAllocator

from operators.common.launch import launch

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
        # 保留 sigmoid 的 BF16 舍入点，beta 以 FP32 写出。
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
            (Int32, Int32, Int64),
            tokens, heads, ba.stride(0),
        )
    return gate, beta


@cute.kernel
def _transpose(pool: cute.Pointer, fi: cute.Pointer, slots: cute.Pointer, capacity: Int64, stride: Int64,
               heads: cutlass.Constexpr, kd: cutlass.Constexpr, vd: cutlass.Constexpr, gather: cutlass.Constexpr):
    block, h, n = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    slot = cute.make_tensor(slots + n, (1,))[0]
    if (slot < 0) | (slot >= capacity):
        llvm.inline_asm(None, [], 'trap;', '', has_side_effects=True)
    p = cute.make_tensor(pool + slot * stride + Int64(h) * kd * vd, cute.make_layout((kd, vd), stride=(vd, 1)))
    f = cute.make_tensor(fi + (Int64(n) * heads + h) * vd * kd, cute.make_layout((vd, kd), stride=(kd, 1)))
    tile = SmemAllocator().allocate_tensor(Float32, cute.make_layout((32, 32), stride=(33, 1)))
    k0, v0 = block // cute.ceil_div(vd, 32) * 32, block % cute.ceil_div(vd, 32) * 32
    for i in cutlass.range_constexpr(4):
        r, c = tid // 32 + i * 8, tid % 32
        if cutlass.const_expr(gather):
            if (k0 + r < kd) & (v0 + c < vd):
                tile[r, c] = Float32(p[k0 + r, v0 + c])
        else:
            if (k0 + c < kd) & (v0 + r < vd):
                tile[r, c] = f[v0 + r, k0 + c]
    cute.arch.sync_threads()
    for i in cutlass.range_constexpr(4):
        r, c = tid // 32 + i * 8, tid % 32
        if cutlass.const_expr(gather):
            if (k0 + c < kd) & (v0 + r < vd):
                f[v0 + r, k0 + c] = tile[c, r]
        else:
            if (k0 + r < kd) & (v0 + c < vd):
                p[k0 + r, v0 + c] = p.element_type(tile[c, r])


@cute.jit
def _launch_transpose(pool: cute.Pointer, fi: cute.Pointer, slots: cute.Pointer, n: Int32, capacity: Int64, stride: Int64,
            heads: cutlass.Constexpr, kd: cutlass.Constexpr, vd: cutlass.Constexpr, gather: cutlass.Constexpr,
            stream: cuda.CUstream):
    _transpose(pool, fi, slots, capacity, stride, heads, kd, vd, gather).launch(
        grid=(cute.ceil_div(kd, 32) * cute.ceil_div(vd, 32), heads, n), block=(256, 1, 1), stream=stream)


def _copy(pool, fi, rows, gather):
    if (not pool.is_cuda or any(t.device != pool.device for t in (fi, rows)) or pool.ndim != 4
            or fi.ndim != 4 or not fi.is_contiguous() or fi.dtype != torch.float32
            or pool.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError('invalid state pool or FlashInfer workspace')
    n, h, v, k = fi.shape
    if (pool.shape[1:] != (h, k, v) or pool.stride()[1:] != (k * v, v, 1) or n > 65535 or h > 65535
            or rows.shape != (n,) or rows.dtype != torch.int64 or not rows.is_contiguous()):
        raise ValueError('invalid pool layout or state slots')
    if fi.numel():
        launch(_launch_transpose, (pool, fi, rows), (BFloat16 if pool.dtype == torch.bfloat16 else Float32, Float32, Int64),
               (Int32, Int64, Int64, h, k, v, gather), n, pool.size(0), pool.stride(0))


def checkpoint_gather_flashinfer(pool, rows, dst):
    _copy(pool, dst, rows, True)


def checkpoint_scatter_flashinfer(src, pool, rows):
    _copy(pool, src, rows, False)
