"""GDN 单步 decode 与多位置 verify 的分派、编译和发射。"""

import math
from functools import cache

import torch

__all__ = [
    "gdn_decode_core_packed",
    "gdn_decode_core_simt_multi_packed",
    "verify5_conv_gated",
]

_COMPILED = {}


def gdn_decode_core_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    out: torch.Tensor,
    v_tile: int | None = None,
    scale: float = 128**-0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """T=1，按 slot 原地更新 BF16/FP32 pool，并写入调用方提供的 BF16 raw out[B,32,128]。

    输入是 post-conv [Q|K|V]、投影 [b|a]，两者支持带行距的 view。pool 为连续的
    [capacity,HV=32,V=128,K=128]。调用方保证 slot 在 [0,capacity) 内且互异，pool/out
    不与其他参数重叠。SM89 / SM120 默认 B <= 4 用 V32，否则用 V64；RTX 5090 的 B=8
    BF16 状态池也用 V32。其他架构保留 V128。
    按 (device, v_tile, dt_bias.dtype, pool 的 16 字节对齐) 预热后可在当前流 capture。
    """
    return _run(mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots, out, v_tile, scale, eps, None)


def gdn_decode_core_simt_multi_packed(mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots,
                                      out_slots, verify_cu, *, out, v_tile=None, scale=128**-0.5, eps=1e-6):
    """按 verify_cu 的实际长度推进 SIMT 递归；显式指定 v_tile 使用通用逐步实现。"""
    return _run(mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots, out, v_tile, scale, eps,
                (out_slots, verify_cu))


def verify5_conv_gated(qkv, ba, z, A_log, dt_bias, pool, slots, writes, cu, history, taps, norm, *, out,
                       norm_eps=1e-6):
    """5090 满 B1T5：projected QKV -> gated BF16。写五份 recurrent 与 conv checkpoint。

    writes 的有效槽互异，允许第一个是活动槽。qkv 不被改写，两次 launch 必须在同一流。
    """
    from .gated_norm import _check_gated_inputs
    from .verify5 import _compile_verify_conv_epilogue

    _check_gated_inputs(out, z, norm, out)
    if (out.shape != (5, 32, 128) or out.device != qkv.device
            or not math.isfinite(norm_eps) or norm_eps <= 0):
        raise ValueError("invalid B1T5 gated output or epsilon")
    with torch.cuda.device(qkv.device):
        epilogue = _compile_verify_conv_epilogue(qkv.device)
        _run(qkv, ba, A_log, dt_bias, pool, slots, out, None, 128**-0.5, 1e-6, (writes, cu), (history, taps))
        epilogue(*(t.data_ptr() for t in (out, z, norm, qkv, history, slots, writes)), qkv.stride(0),
                 z.stride(0), norm_eps, torch.cuda.current_stream().cuda_stream)
    return out


@cache
def _is_rtx5090(device):
    return torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"


def _auto_plan(device, batch, rows, verify_width, state_dtype):
    cap = torch.cuda.get_device_capability(device)
    if verify_width is None and batch == 8 and state_dtype == torch.bfloat16 and cap == (12, 0) and _is_rtx5090(device):
        return 32, None
    if verify_width is not None and cap == (12, 0) and _is_rtx5090(device):
        full = rows == 5 * batch
        if verify_width == 5:
            if batch == 1 and full:
                return 32, (8, True)
            if batch == 4:
                return (128, (2, True)) if full else (32, (8, False))
            if batch == 16 and full:
                return 128, (8, True)
    if cap in {(8, 9), (12, 0)}:
        return (32 if batch <= 4 else 64), None
    return 128, None


def _compile_verify(v_tile, verify5, bf16_bias, aligned_pool, fp32_pool, fused_conv):
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Float32, Int32, Int64, cute
    from cutlass.cute.runtime import make_ptr

    state_type = Float32 if fp32_pool else BFloat16
    if verify5 is None:
        from .decode import VerifySimt

        kernel = VerifySimt(v_tile, state_type)
    else:
        from .verify5 import ConvVerify5, Verify5

        split, full = verify5
        kernel = ConvVerify5(v_tile, split, full, fused_conv) if fused_conv else Verify5(v_tile, split, full)
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, state_type,
             Int64, Int64, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    if fused_conv:
        ptrs += [make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=8) for _ in range(2)]
    return cute.compile(kernel, *ptrs, Int32(1), Int64(1), Int64(5), Int32(5), Int64(8192),
                        Int64(64), Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")


def _run(mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots, out, v_tile, scale, eps, metadata, conv=None):
    tensors = (mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots, out)
    device = mixed_qkv.device
    if device.type != "cuda" or any(t.device != device for t in tensors):
        raise ValueError("GDN Decode requires tensors on the same CUDA device")
    if v_tile is not None and (v_tile not in (32, 64, 128) or not isinstance(v_tile, int)):
        raise ValueError("v_tile must be 32, 64 or 128")
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(eps) and eps > 0):
        raise ValueError("scale and eps must be positive and finite")
    if mixed_qkv.ndim != 2 or recurrent_state.ndim != 4:
        raise ValueError("expected mixed_qkv[B,8192], recurrent_state[capacity,HV=32,V=128,K=128]")
    rows, capacity = mixed_qkv.size(0), recurrent_state.size(0)
    batch = rows if metadata is None else state_slots.numel()
    if metadata is not None:
        writes, cu = metadata
        if (not 0 < batch <= rows or writes.ndim != 2 or writes.size(0) != batch or not 0 < writes.size(1) < 2**31
                or cu.shape != (batch + 1,) or any(t.device != device or t.dtype != torch.int64
                                                   or not t.is_contiguous() for t in metadata)):
            raise ValueError("invalid packed SIMT Verify slot metadata")
    if batch > min(65535, capacity):
        raise ValueError("batch exceeds grid or pool capacity")
    bf16 = torch.bfloat16
    specs = (
        (mixed_qkv, (rows, 8192), (bf16,)), (ba, (rows, 64), (bf16,)),
        (A_log, (32,), (torch.float32,)), (dt_bias, (32,), (bf16, torch.float32)),
        (recurrent_state, (capacity, 32, 128, 128), (bf16, torch.float32)), (state_slots, (batch,), (torch.int64,)),
        (out, (rows, 32, 128), (bf16,)),
    )
    for i, (tensor, shape, dtypes) in enumerate(specs):
        if tensor.shape != shape or tensor.dtype not in dtypes:
            raise ValueError(f"argument {i}: expected {shape} {dtypes}, got {tensor.shape} {tensor.dtype}")
        if i < 2:
            if tensor.stride(1) != 1 or (rows > 1 and tensor.stride(0) < shape[1]):
                raise ValueError("packed input requires dense, non-overlapping rows (padding allowed)")
        elif not tensor.is_contiguous():
            raise ValueError(f"argument {i} must be contiguous")
    if not batch:
        return out
    verify5 = None
    if v_tile is None:
        verify_width = writes.size(1) if metadata is not None else None
        v_tile, verify5 = _auto_plan(device, batch, rows, verify_width, recurrent_state.dtype)
    fp32_pool = recurrent_state.dtype == torch.float32
    if fp32_pool:
        # Verify5 的 carry 固定为 BF16；FP32 池走保留完整跨步精度的 SIMT kernel。
        verify5 = None
    if conv is not None:
        if verify5 is None or batch != 1 or rows != 5:
            raise ValueError("fused conv requires the RTX 5090 full B=1 Verify5 plan")
        history, weight = conv
        if (history.shape != (capacity, 8192, 4) or weight.shape != (8192, 4)
                or any(t.device != device or t.dtype != bf16 or not t.is_contiguous() or t.data_ptr() % 8 for t in conv)):
            raise ValueError("invalid Verify5 BF16 conv history or taps")
    # 连续 BF16 view 的 storage_offset 可能使池首地址不满足宽访存对齐。
    aligned_pool = recurrent_state.data_ptr() % 16 == 0
    key = (device, v_tile, dt_bias.dtype, aligned_pool, metadata is not None, verify5, conv is not None, fp32_pool)
    with torch.cuda.device(device):
        compiled = _COMPILED.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up GDN CuTe Decode before graph capture")
            if metadata is None:
                from .decode import compile_decode

                compiled = compile_decode(v_tile, dt_bias.dtype == bf16, aligned_pool, fp32_pool)
            else:
                compiled = _compile_verify(v_tile, verify5, dt_bias.dtype == bf16, aligned_pool, fp32_pool, conv is not None)
            _COMPILED[key] = compiled
        sizes = (batch, capacity)
        if metadata is not None:
            tensors = (*tensors[:-1], *metadata, out)
            sizes += (rows, writes.size(1))
        if conv is not None:
            tensors = (*tensors, *conv)
        compiled(*(t.data_ptr() for t in tensors), *sizes, mixed_qkv.stride(0), ba.stride(0), scale, eps,
                 torch.cuda.current_stream().cuda_stream)
    return out
