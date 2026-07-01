"""FP8 E4M3×FP8 E4M3→FP32 GEMM（Triton），反量化融进 epilogue（后端 B，见 spec §6）。

结构直接复刻 `operators/gemm/triton/kernel.py`（INT8 版）：权重 ``b`` 布局
``[N, K]``，kernel 内把 ``b`` 当 ``[K, N]`` 索引（隐式转置，省一次物理拷贝，
``b`` 沿 K 连续正是 ``tl.dot`` 想要的布局）。唯一算法差异是累加器 dtype 从
``int32`` 换成 ``float32``——``tl.dot`` 对 FP8 输入只支持 FP32 累加，这正是
spec §6 恒等式 ``Y[i,j] = (Σ_k qA·qW)·sA[i]·sW[j]`` 依赖的精度前提：缩放因子是
事后一次性乘上去的秩 1 外积，不参与求和，求和本身必须先在 FP32 精度下做完。

溢出核算（spec §6）：E4M3 幅值上限 448，Qwen3-4B 最大 K=9728（``down_proj`` 输入），
最坏单元素乘积量级 ``448²≈2.0e5``，K 项累加上限 ``448²·9728≈1.95e9``，FP32 可精确
表示到 2^24≈1.68e7——**这个量级已经超出 FP32 精确整数范围**，意味着累加本身在
FP32 下会有相对误差（量级 1e-7，FP32 的 ULP），但不会溢出（FP32 最大值 ~3.4e38，
1.95e9 远小于它）。这与 INT32 累加逐位精确不同：FP8 路径的正确性判据只能是
"数值接近"而不是"逐位相等"，测试因此用 SQNR/相对误差而不是精确对拍。

参照并核实过的一份 Hopper（SM90）FP8 实现及其 DEV_LOG：在 H20 上开发的 per-tensor /
per-block 方案（CUTLASS + CuTe），曾作为独立探索迁入本仓，因硬件目标（WGMMA vs sm_89）
与量化粒度（per-tensor/per-block vs per-token×per-channel）都不适用而移除，其可复用
结论保留在下面三条里。核实结论——它的两条经验哪些能搬、哪些不能搬到
RTX 4070 SUPER（sm_89）：

* **能搬且已经在用**：FP8 张量必须以 ``torch.float8_e4m3fn`` 原生 dtype 直传
  ``tl.load``/``tl.dot``，不能先 ``.to(tl.float16)`` 再算——那份 DEV_LOG 记录了
  H20 上转成 FP16 会退化成 HMMA、吞吐掉到 0.7×FP16 的教训。本 kernel 全程没有
  任何中间 cast，`a`/`b` 从 `tl.load` 到 `tl.dot` 都是 fp8。
* **不能直接搬的结论**："B 用 (N,K) 原生布局 + ``tl.trans`` 比 (K,N) 直接存储快 3×"
  是 H20 上的实测，不能假设在 sm_89 上同样成立或同样适用于本 kernel 已经用的
  「stride 隐式转置」写法。已用 `benchmarks/fp8_gemm_probe.py` 之外的独立脚本在本卡
  上对比这两种写法（Qwen3-4B 四个真实投影 × M∈{1,8,64,512,4096}），结果两者吞吐
  差异在 1% 噪声范围内、输出逐位一致——说明 Triton 编译器在 sm_89 上把两种写法编译
  成了等价访存，`tl.trans` 不是必需的，继续沿用与 INT8 版一致的隐式转置写法。
* **完全不搬**：per-tensor / per-block（128 along K）两种量化粒度。本 kernel 固定
  per-token（激活）× per-channel（权重）——这是 spec §3 的匹配表要求，也是 Commit
  0A 实测 llm-compressor `FP8_DYNAMIC` 产物的真实粒度；per-block 是 spec §1/§3
  显式列为非目标的 FP8_BLOCK，`myvllm/quant/scheme.py` 会显式拒绝，不是这里能不能
  实现的问题，是契约上不接受。

顺带验证了一个额外事实（供 spec §6/§9 参照，不外推）：本 kernel 在 M=4096 时四个
投影稳定在 ~136-145 TFLOPs/s，仍明显低于 INT8 同形状的 220+ TFLOPs/s（见
`benchmarks/fp8_gemm_probe.py` 记录），但显著优于后端 A 的逐行/逐列缩放路径在
同形状下的 ~53 TFLOPs/s——这印证了 spec §8.2 的结论：后端 B 才是 prefill 区间
应该选的路径。
"""

import torch
import triton
import triton.language as tl

__all__ = ["fp8_gemm_triton_epilogue", "m_bucket"]

# 与 operators/gemm/triton/kernel.py 同一分桶策略：把 autotune key 里的 M 归到
# 2 的幂桶，避免每个新 M 都触发一次配置扫描（约 2 秒）。
M_BUCKET_CAP = 128


def m_bucket(m: int) -> int:
    return min(1 << max(0, m - 1).bit_length(), M_BUCKET_CAP) if m > 1 else 1


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        # 借自模块 docstring 记载的那份 H100/H20 FP8 实现的调优起点
        # （BLOCK_N=256），在 sm_89 上按 fp8_b_layout_probe 实测对比只是"多一个候选
        # 不吃亏"（autotune 会按实测选，不会强行用它），未单独证明它是最优。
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
    # b 视作 [K, N]：行 offs_k、列 offs_n（"隐式转置"，同 INT8 版）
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
    c = c.to(C_ptr.dtype.element_ty)  # 跟随输出 tensor dtype（fp16 / bf16）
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

    与 ``operators.gemm.triton.int8_gemm`` 同一调用约定：``b`` 是 ``nn.Linear``
    权重布局，融合 per-row/per-col 反量化，``out_dtype`` 需与调用方激活 dtype 一致。
    """
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError(f"a/b 必须为 float8_e4m3fn，实际为 {a.dtype}/{b.dtype}")
    m, k = a.shape
    n, kb = b.shape
    if k != kb:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")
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
