"""Triton INT8×INT8→INT32 GEMM，在 epilogue 以 FP32 per-row scale 反量化。

``b`` 保持 ``[N, K]`` 的 ``nn.Linear`` 布局并按 ``[K, N]`` 索引，以计算 ``a @ b.T`` 而不物理转置。
"""

import torch
import triton
import triton.language as tl

__all__ = ["int8_gemm", "m_bucket", "M_BUCKET_CAP"]


# autotune 的 M 分桶上限：配置表里最大的 BLOCK_M 就是 128，M 超过它之后
# 最优配置不再随 M 变化，故所有 M>128 共用一个桶。
M_BUCKET_CAP = 128


def m_bucket(m: int) -> int:
    """把 M 归到 2 的幂桶（上限 M_BUCKET_CAP），作为 autotune 的 key。

    autotune 若直接按 key=["M",...] 分档，每个未见 M 都会触发一次配置扫描。M 在
    预填充是本步 token 数、解码是本步序列数，线上取值连续；首次扫描属于调优，不能
    混入推理延迟。
    分桶把档数钉死为 8 个（1/2/4/…/128），扫描总次数因此有界。
    配置表按 BLOCK_M 的 2 倍关系分档，桶内选同一配置不损失性能。
    """
    return min(1 << max(0, m - 1).bit_length(), M_BUCKET_CAP) if m > 1 else 1


# 配置表覆盖运行时 GEMM shape；数值正确性不依赖某个固定配置被选中。
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=8),
    ],
    key=["M_BUCKET", "N", "K"],
)
@triton.jit
def _int8_gemm_kernel(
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remain = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remain), other=0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_remain) & (offs_n[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # epilogue：反量化融合，int32 累加结果不落 HBM。
    a_scale = tl.load(As_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    b_scale = tl.load(Bs_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    c = acc.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    c = c.to(C_ptr.dtype.element_ty)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def int8_gemm(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor,
              out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)，融合 per-row 反量化。

    out_dtype 需与调用方激活 dtype 一致（引擎为 bf16，测试为 fp16）。
    """
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    # epilogue 直接按元素序读 As_ptr/Bs_ptr（不传 scale stride）：非连续视图会静默读到
    # 相邻位置的值，结果错得没有任何运行期迹象。这里选择拒绝，而不是支持任意 stride。
    assert a_scale.is_contiguous() and b_scale.is_contiguous(), "a_scale/b_scale 必须连续；请先 .contiguous()"
    M, K = a.shape
    N, Kb = b.shape
    assert K == Kb, f"K mismatch {K} vs {Kb}"
    assert a_scale.numel() == M and b_scale.numel() == N, "a_scale/b_scale 元素数必须分别等于 M/N"
    c = torch.empty((M, N), dtype=out_dtype, device=a.device)
    if M == 0 or N == 0:
        return c
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _int8_gemm_kernel[grid](
        a, b, c, a_scale, b_scale,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        m_bucket(M),
    )
    return c
