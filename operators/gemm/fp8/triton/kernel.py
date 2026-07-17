"""FP8 E4M3 GEMM 的 Triton epilogue backend：``a`` 为 ``[M, K]``，``b`` 保持 ``[N, K]`` 并按 ``[K, N]`` 索引，以 FP32 累加 ``a @ b.T`` 而不物理转置。

只接受 compressed-tensors 的 per-token activation 与 per-channel weight scale，并在 epilogue 相乘；不接受 per-block 格式。
"""

import torch
import triton
import triton.language as tl

__all__ = ["fp8_gemm_triton_epilogue", "m_bucket"]

# 与 operators/gemm/int8/triton/kernel.py 同一分桶策略：把 autotune key 里的 M 归到
# 2 的幂桶，避免每个新 M 都触发一次配置扫描（约 2 秒）。
M_BUCKET_CAP = 128


def m_bucket(m: int) -> int:
    return min(1 << max(0, m - 1).bit_length(), M_BUCKET_CAP) if m > 1 else 1


# 配置表只定义可选 launch 形状；数值测试不依赖某个固定配置被选中。
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        # BLOCK_N=256 保留为待筛选候选；autotune 按实际测量选择，不预设其适用性。
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64}, num_stages=4, num_warps=8),
    ],
    key=["M_BUCKET", "N", "K"],
)
@triton.jit
def _fp8_gemm_kernel(
    A_ptr, B_ptr, C_ptr, As_ptr, Bs_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    M_BUCKET,   # 仅参与 autotune key 的分档，kernel 主体不读
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    # b 视作 [K, N]：行 offs_k、列 offs_n（"隐式转置"）
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remain = K - k * BLOCK_K
        # other=0.0：越界位置补 0（FP8 网格上可精确表示的值），不污染累加。
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remain), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_remain) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # epilogue：反量化融合，FP32 累加结果不落 HBM。
    a_scale = tl.load(As_ptr + offs_m, mask=offs_m < M, other=0.0)
    b_scale = tl.load(Bs_ptr + offs_n, mask=offs_n < N, other=0.0)
    c = acc * a_scale[:, None] * b_scale[None, :]
    c = c.to(C_ptr.dtype.element_ty)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def fp8_gemm_triton_epilogue(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``a[float8_e4m3fn,(M,K)] @ b[float8_e4m3fn,(N,K)].T -> out_dtype (M,N)``。

    与 ``operators.gemm.int8.triton.int8_gemm`` 同一调用约定：``b`` 是 ``nn.Linear``
    权重布局，融合 per-row/per-col 反量化，``out_dtype`` 需与调用方激活 dtype 一致。
    """
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError(f"a/b 必须为 float8_e4m3fn，实际为 {a.dtype}/{b.dtype}")
    m, k = a.shape
    n, kb = b.shape
    if k != kb:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")
    # epilogue 按元素序读 As_ptr/Bs_ptr（不传 scale stride），非连续视图会静默读错元素。
    if not a_scale.is_contiguous() or not b_scale.is_contiguous():
        raise ValueError("a_scale/b_scale 必须连续；请先 .contiguous()")
    if a_scale.numel() != m or b_scale.numel() != n:
        raise ValueError("a_scale/b_scale 元素数必须分别等于 M/N")
    c = torch.empty((m, n), dtype=out_dtype, device=a.device)
    if m == 0 or n == 0:
        return c
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"]))
    _fp8_gemm_kernel[grid](
        a, b, c, a_scale, b_scale,
        m, n, k,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        m_bucket(m),
    )
    return c
