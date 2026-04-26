"""INT8×INT8→INT32 GEMM（Triton），反量化融进 epilogue。

- int8_gemm:           triton 实现，输出 fp16
- reference_int8_gemm: 精确 int32 参考（正确性 oracle）

权重 b 布局为 [N, K]（与 nn.Linear 权重一致），计算 a @ b.T。
a_scale per-row(M)，b_scale per-row(N)，epilogue: acc.f32 * a_scale * b_scale。
"""
import torch
import triton
import triton.language as tl


# autotune 的 M 分桶上限：配置表里最大的 BLOCK_M 就是 128，M 超过它之后
# 最优配置不再随 M 变化，故所有 M>128 共用一个桶。
M_BUCKET_CAP = 128


def m_bucket(m: int) -> int:
    """把 M 归到 2 的幂桶（上限 M_BUCKET_CAP），作为 autotune 的 key。

    autotune 直接按 key=["M",...] 分档时，每出现一个没见过的 M 就跑一次约两秒的
    配置扫描。M 在预填充是本步 token 数、解码是本步序列数，线上取值连续，
    等于每来一个新长度的请求就在它的首字延迟里塞进两秒——那是调优不是推理。
    分桶把档数钉死为 8 个（1/2/4/…/128），扫描总次数因此有界。
    配置表按 BLOCK_M 的 2 倍关系分档，桶内选同一配置不损失性能。
    """
    return min(1 << max(0, m - 1).bit_length(), M_BUCKET_CAP) if m > 1 else 1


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
    # b 视作 [K, N]: 行 offs_k、列 offs_n
    # "隐式转置"省去物理拷贝
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remain = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remain), other=0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_remain) & (offs_n[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # epilogue:反量化融合,int32 不落 HBM
    a_scale = tl.load(As_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    b_scale = tl.load(Bs_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    c = acc.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    c = c.to(C_ptr.dtype.element_ty)  # 跟随输出 tensor dtype（fp16 / bf16）
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    # 全程只写了一次HBM
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def int8_gemm(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor,
              out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)，融合 per-row 反量化。

    out_dtype 需与调用方激活 dtype 一致（引擎为 bf16，测试为 fp16）。
    """
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    M, K = a.shape
    N, Kb = b.shape
    assert K == Kb, f"K mismatch {K} vs {Kb}"
    c = torch.empty((M, N), dtype=out_dtype, device=a.device)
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


def reference_int8_gemm(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor) -> torch.Tensor:
    """精确整数参考: (a @ b.T) * a_scale * b_scale -> fp16。

    用 float64 做整数 matmul：int8 乘积累加最大约 127*127*K，远在 float64
    精确整数范围（2^53）内，故结果与 int32 累加逐位一致，且不受 CUDA int
    matmul 未实现 / torch._int_mm 尺寸下限（M>=16）的限制。
    """
    acc = a.to(torch.float64) @ b.to(torch.float64).t()  # [M, N]，精确整数
    out = acc * a_scale.to(torch.float64)[:, None] * b_scale.to(torch.float64)[None, :]
    return out.to(torch.float16)
