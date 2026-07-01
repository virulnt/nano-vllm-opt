"""W4A16 的固定 Triton 生产 kernel。

权重布局为 ``qweight[K/8, N] int32``：每个 int32 按低位优先保存八个带固定零点 8
的 int4；``scales[K/group_size, N]``。kernel 在读取权重时完成解包和反量化，不产生
完整的稠密权重副本。

这是 ``quantization=\"w4a16\"`` 的唯一执行路径；不提供后端选择或 fallback。
"""

import torch
import triton
import triton.language as tl

__all__ = ["w4a16_gemm"]


# The largest candidate tile has BLOCK_M=64. Above 128 rows the autotuner
# does not need finer M distinctions, so use the same bounded key policy as
# the production W8A8 GEMM path.
_M_BUCKET_CAP = 128


def _m_bucket(m: int) -> int:
    return min(1 << max(0, m - 1).bit_length(), _M_BUCKET_CAP) if m > 1 else 1


# Backend variants are gone, but this fixed path retains the established tile set;
# Triton's runtime autotuner selects one configuration for each bounded shape key.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
    ],
    key=["M_BUCKET", "N", "K"],
)
@triton.jit
def _w4a16_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    M_BUCKET,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_qk: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_sg: tl.constexpr,
    stride_sn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        ks = k_start + offs_k
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + ks[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        words = tl.load(
            q_ptr + (ks[:, None] // 8) * stride_qk + offs_n[None, :] * stride_qn,
            mask=(ks[:, None] < K) & (offs_n[None, :] < N),
            other=0,
        )
        shifts = (ks % 8) * 4
        q = ((words >> shifts[:, None]) & 0xF).to(tl.float32) - 8.0
        scales = tl.load(
            scale_ptr + (ks[:, None] // GROUP_SIZE) * stride_sg + offs_n[None, :] * stride_sn,
            mask=(ks[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        weight = (q * scales).to(x.dtype)
        acc += tl.dot(x, weight)

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def w4a16_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """计算 ``x @ dequant(qweight).T``，返回与激活相同的浮点类型。"""
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"W4A16 激活仅支持 fp16/bf16，实际为 {x.dtype}")
    if qweight.dtype != torch.int32 or scales.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4A16 权重必须为 int32 packed，scale 必须为 fp16/bf16")
    k = qweight.shape[0] * 8
    n = qweight.shape[1]
    if group_size <= 0:
        raise ValueError(f"W4A16 group_size 必须为正整数，实际为 {group_size}")
    if k % group_size:
        raise ValueError(f"W4A16 group_size={group_size} 必须整除 K={k}")
    if x.shape[-1] != k or tuple(scales.shape) != (k // group_size, n):
        raise ValueError(
            f"W4A16 形状不匹配：x={tuple(x.shape)}, q={tuple(qweight.shape)}, "
            f"scale={tuple(scales.shape)}, group_size={group_size}"
        )
    flat = x.reshape(-1, k).contiguous()
    out = torch.empty((flat.shape[0], n), dtype=x.dtype, device=x.device)
    grid = lambda meta: (
        triton.cdiv(flat.shape[0], meta["BLOCK_M"]),
        triton.cdiv(n, meta["BLOCK_N"]),
    )
    _w4a16_kernel[grid](
        flat,
        qweight,
        scales,
        out,
        flat.shape[0],
        n,
        k,
        group_size,
        _m_bucket(flat.shape[0]),
        flat.stride(0),
        flat.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out.reshape(*x.shape[:-1], n)
