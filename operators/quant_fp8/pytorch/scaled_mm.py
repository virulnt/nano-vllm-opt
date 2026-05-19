"""后端 A：``torch._scaled_mm`` 原生逐行/逐列缩放 FP8 GEMM。

cuBLASLt 对 FP8 matmul 有硬约束（Commit 0B 实测钉死，不是文档假设）：**A 必须行主序、
B 必须列主序**，否则报 ``Expected b.stride(0) == 1``。``b`` 入参是 ``nn.Linear`` 权重
布局 ``[N, K]`` 行主序，``b.t()`` 得到 ``[K, N]``、``stride=(1, K)``——天然列主序，
零拷贝满足这个约束，不需要调用方预先转置。

逐行 ``scale_a`` 要求形状 ``[M, 1]``、逐列 ``scale_b`` 要求 ``[1, N]``（不是 `[M]`/`[N]`
这种一维形状，cuBLASLt 用形状区分"逐张量"和"逐行/列"两种缩放模式）。

已知的性能特征（Commit 0B 实测，见 spec §8.2，不是本文件要修的缺陷）：这条逐行/逐列
缩放路径在 RTX 4070 SUPER 上比 ``torch._scaled_mm`` 的逐张量缩放路径慢约 2.6×，
M>=512 时明显不如后端 B（``operators/quant_fp8/triton/``）与 INT8。`myvllm/quant/backend.py`
的选路逻辑据此优先在大 M 用后端 B，这里只负责把后端 A 的调用约定包成统一签名。

**Commit 4 实测发现的正确性缺陷（不是性能问题，是数值错误）**：``torch._scaled_mm``
在当前环境（torch 2.10.0+cu128，sm_89）下，逐行 × 逐列缩放（``scale_a``/``scale_b``
是 ``[M,1]``/``[1,N]`` 而不是标量）配合 ``out_dtype=torch.float16`` 时**不报错，但
结果错误**——多次独立随机种子复现，输出幅值稳定偏大 60~90 倍，与精确 float64 参考值
完全不符；同样的逐行/逐列缩放配合 ``out_dtype=torch.bfloat16`` 数值正确（对拍误差在
bf16 舍入量级），逐张量缩放（标量 scale）配合 fp16 输出也正确——问题精确定位在
"逐行/逐列缩放 × fp16 输出"这一个组合。本函数据此**只接受 bf16 输出**，显式拒绝其他
dtype，不静默传递给 cuBLASLt 产生错误数字。这是本环境（cuBLASLt 版本 + sm_89）的
限制还是 PyTorch 已知 issue 未查证，调用方需要 fp16 输出时必须走后端 B
（``operators/quant_fp8/triton/``，两种输出 dtype 都已验证正确）。

**Commit 6 实测发现的另一处 cuBLASLt 硬约束**：``K``（``a``/``b`` 的规约维）与 ``N``
（``b`` 的输出维）都必须整除 16，否则 ``torch._scaled_mm`` 直接抛
``RuntimeError``（``mat1``/``mat2`` shape 不整除 16），``M`` 没有这个限制。
Qwen3-4B 全部四类投影的 K（2560/4096/9728）与 N（对应各层输出通道）都整除 16，
生产路径不会撞上；但 `myvllm/quant/backend.py` 的 `auto_probe` 在给任意
``(N, K)`` 做可行性/吞吐测量时必须提前判断这条件，不能让测量本身崩溃——已在
``_measure_and_pick`` 的 ``scaled_mm_eligible`` 判据里补上。
"""

from __future__ import annotations

import torch

__all__ = ["fp8_gemm_scaled_mm"]


def fp8_gemm_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``a[float8_e4m3fn,(M,K)] @ b[float8_e4m3fn,(N,K)].T -> out_dtype (M,N)``。

    与 ``operators.gemm.triton.int8_gemm`` 同一调用约定：``b`` 是 ``nn.Linear``
    权重布局，``a_scale``/``b_scale`` 都是一维 ``[M]``/``[N]``，本函数内部转换成
    ``torch._scaled_mm`` 要求的 ``[M,1]``/``[1,N]``。
    """
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError(f"a/b 必须为 float8_e4m3fn，实际为 {a.dtype}/{b.dtype}")
    if out_dtype is not torch.bfloat16:
        # 见模块 docstring：逐行/逐列缩放配合 fp16 输出在本环境下实测数值错误
        # （不报错但幅值偏大 60~90x），只接受 bf16，不静默传给 cuBLASLt。
        raise ValueError(
            f"torch._scaled_mm 逐行/逐列缩放在本环境只验证过 bf16 输出，"
            f"fp16 已实测数值错误；收到 out_dtype={out_dtype}"
        )
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a/b 必须为二维")
    m, k = a.shape
    n, kb = b.shape
    if k != kb:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")
    if k % 16 != 0 or n % 16 != 0:
        # cuBLASLt 硬约束（见模块 docstring 的 Commit 6 记录）：不整除 16 时它自己
        # 会抛一句难定位的 "mat1/mat2 shape 不整除 16"，这里提前给出可定位的报错。
        raise ValueError(
            f"torch._scaled_mm 要求 K、N 都整除 16，实际 K={k} N={n}"
        )
    if a_scale.shape != (m,) or b_scale.shape != (n,):
        raise ValueError(
            f"a_scale/b_scale 必须是一维 [{m}]/[{n}]，实际 "
            f"{tuple(a_scale.shape)}/{tuple(b_scale.shape)}"
        )
    if m == 0 or n == 0:
        return torch.empty((m, n), dtype=out_dtype, device=a.device)

    b_col = b.t()  # [K, N] 列主序，零拷贝（见模块 docstring）
    scale_a = a_scale.reshape(m, 1).float()
    scale_b = b_scale.reshape(1, n).float()
    return torch._scaled_mm(a, b_col, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype)
