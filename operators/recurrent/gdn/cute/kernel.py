"""Qwen3.5-9B CuTe Raw Decode 实验入口，不参与 serving 的默认分派。"""

import math

import torch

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
    """T=1，按 slot 原地更新 BF16 pool，并写入调用方提供的 BF16 raw out[B,32,128]。

    输入是 post-conv [Q|K|V]、投影 [b|a]，两者支持带行距的 view。pool 为连续的
    [capacity,32,K=128,V=128]。调用方保证 slot 在 [0,capacity) 内且互异，pool/out
    不与其他参数重叠。SM89 默认 B=1 用 V32，其余用 V64；其他架构保留 V128。
    按 (device, v_tile, dt_bias.dtype, pool 的 8 字节对齐) 预热后可在当前流 capture。
    """
    tensors = (mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots, out)
    device = mixed_qkv.device
    if device.type != "cuda" or any(t.device != device for t in tensors):
        raise ValueError("GDN Decode requires tensors on the same CUDA device")
    if v_tile is not None and (v_tile not in (32, 64, 128) or not isinstance(v_tile, int)):
        raise ValueError("v_tile must be 32, 64 or 128")
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(eps) and eps > 0):
        raise ValueError("scale and eps must be positive and finite")
    if mixed_qkv.ndim != 2 or recurrent_state.ndim != 4:
        raise ValueError("expected mixed_qkv[B,8192], recurrent_state[capacity,32,128,128]")
    batch, capacity = mixed_qkv.size(0), recurrent_state.size(0)
    if batch > min(65535, capacity):
        raise ValueError("batch exceeds grid or pool capacity")
    bf16 = torch.bfloat16
    specs = (
        (mixed_qkv, (batch, 8192), (bf16,)), (ba, (batch, 64), (bf16,)),
        (A_log, (32,), (torch.float32,)), (dt_bias, (32,), (bf16, torch.float32)),
        (recurrent_state, (capacity, 32, 128, 128), (bf16,)), (state_slots, (batch,), (torch.int64,)),
        (out, (batch, 32, 128), (bf16,)),
    )
    for i, (tensor, shape, dtypes) in enumerate(specs):
        if tensor.shape != shape or tensor.dtype not in dtypes:
            raise ValueError(f"argument {i}: expected {shape} {dtypes}, got {tensor.shape} {tensor.dtype}")
        if i < 2:
            if tensor.stride(1) != 1 or (batch > 1 and tensor.stride(0) < shape[1]):
                raise ValueError("packed input requires dense, non-overlapping rows (padding allowed)")
        elif not tensor.is_contiguous():
            raise ValueError(f"argument {i} must be contiguous")
    if not batch:
        return out
    if v_tile is None:
        v_tile = (32 if batch == 1 else 64) if torch.cuda.get_device_capability(device) == (8, 9) else 128
    # 连续 BF16 view 的 storage_offset 可能使池首地址不满足宽访存对齐。
    aligned_pool = recurrent_state.data_ptr() % 8 == 0
    key = (device, v_tile, dt_bias.dtype, aligned_pool)
    with torch.cuda.device(device):
        compiled = _COMPILED.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up GDN CuTe Decode before graph capture")
            from .decode import compile_decode

            compiled = _COMPILED[key] = compile_decode(v_tile, dt_bias.dtype == bf16, aligned_pool)
        compiled(*(t.data_ptr() for t in tensors), batch, capacity, mixed_qkv.stride(0), ba.stride(0),
                 scale, eps, torch.cuda.current_stream().cuda_stream)
    return out
