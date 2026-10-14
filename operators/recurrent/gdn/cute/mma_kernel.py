"""实验入口；不参与 serving 的默认分派。"""

import math

import torch

_COMPILED = {}


def gdn_decode_core_mma_multi_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    pool: torch.Tensor,
    state_slots: torch.Tensor,
    out_slots: torch.Tensor,
    verify_cu: torch.Tensor,
    *,
    out: torch.Tensor,
    warps: int = 2,
    scale: float = 128**-0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Post-conv QKV 与 BF16 [slot,HV,128,128] 池；对每行写 BF16 raw 和 BF16 状态。

    Q/K 各 16 个 head；V 支持 32/48 个 head。调用方保证 verify_cu 从 0 严格递增到 rows，
    每序列长度不超过 out_slots 行宽；不同序列读写槽不相交，同序列可覆盖自己的初始槽。
    状态池首地址需 4 字节对齐；所有输出与其他输入不重叠（状态池除外）。需在 CUDA graph capture 外预热。
    """
    tensors = (mixed_qkv, ba, a_log, dt_bias, pool, state_slots, out_slots, verify_cu, out)
    device = mixed_qkv.device
    if device.type != "cuda" or any(t.device != device for t in tensors):
        raise ValueError("GDN MMA requires tensors on the same CUDA device")
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("GDN MMA requires BF16 Tensor Cores (SM80+)")
    if type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError("warps must be 1, 2, 4 or 8")
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(eps) and eps > 0):
        raise ValueError("scale and eps must be positive and finite")
    if mixed_qkv.ndim != 2 or pool.ndim != 4 or state_slots.ndim != 1 or out_slots.ndim != 2:
        raise ValueError("expected 2D QKV, 4D pool, 1D state_slots, 2D out_slots")
    rows, batch, steps = mixed_qkv.size(0), state_slots.size(0), out_slots.size(1)
    capacity, heads = pool.shape[:2]
    if heads not in (32, 48) or not 0 < batch <= min(65535, capacity, rows) or not 0 < steps < 2**31:
        raise ValueError("unsupported GDN MMA heads, batch, or max steps")
    bf16, i64 = torch.bfloat16, torch.int64
    specs = (
        ((rows, 4096 + heads * 128), (bf16,)), ((rows, 2 * heads), (bf16,)),
        ((heads,), (torch.float32,)), ((heads,), (bf16, torch.float32)),
        ((capacity, heads, 128, 128), (bf16,)), ((batch,), (i64,)),
        ((batch, steps), (i64,)), ((batch + 1,), (i64,)), ((rows, heads, 128), (bf16,)),
    )
    for i, (tensor, (shape, dtypes)) in enumerate(zip(tensors, specs, strict=True)):
        if tensor.shape != shape or tensor.dtype not in dtypes:
            raise ValueError(f"argument {i}: expected {shape} {dtypes}, got {tensor.shape} {tensor.dtype}")
        if i < 2:
            if tensor.stride(1) != 1 or (rows > 1 and tensor.stride(0) < shape[1]):
                raise ValueError("packed input requires dense, non-overlapping rows")
        elif not tensor.is_contiguous():
            raise ValueError(f"argument {i} must be contiguous")
    if pool.data_ptr() % 4:
        raise ValueError("BF16 state pool must be 4-byte aligned")
    key = (device, heads, warps, dt_bias.dtype)
    with torch.cuda.device(device):
        compiled = _COMPILED.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up CuTe GDN MMA before CUDA graph capture")
            from .mma_decode import compile_mma_decode

            compiled = _COMPILED[key] = compile_mma_decode(heads, warps, dt_bias.dtype == bf16)
        compiled(*(t.data_ptr() for t in tensors), batch, capacity, rows, steps, mixed_qkv.stride(0),
                 ba.stride(0), scale, eps, torch.cuda.current_stream().cuda_stream)
    return out
