"""Marlin W4A16 GEMM 薄封装（转调 GPTQModel 的 gptqmodel_marlin_kernels）。

复用 LLM-Quantization/GPTQModel 已编译的 Marlin kernel，不重写算法。
输入采用 GPTQ 原生 layout（即 GPTQ checkpoint 直接存的格式）：

    qweight: int32, 形状 (K // 8, N)   —— 8 个 int4 沿 K 方向 LSB-first 打包进一个 int32
    scales:  fp16,  形状 (K // g, N)   —— 每 group 每列一个 scale
    x:       fp16/bf16, 形状 (M, K)
    返回 y:  与 x 同 dtype, 形状 (M, N)

约束（对齐 Task 3 量化配置）：对称量化（zero-point 恒为 8，不单独存）、
desc_act=False（无 act-order 重排，g_idx 走空张量、is_k_full=True）。

Marlin 要求把 GPTQ layout 的 qweight/scales 重排为 Marlin layout（一次性、
按 qweight 张量缓存），之后每次 forward 直接调 kernel。
"""

import weakref

import torch

# 延迟导入：编译扩展缺失时给出可诊断的报错，而非 import 期就崩。
_marlin_kernels = None
_import_error: str | None = None


def _load_kernels():
    global _marlin_kernels, _import_error
    if _marlin_kernels is not None or _import_error is not None:
        return
    try:
        import gptqmodel_marlin_kernels  # 由 GPTQModel 的 gptqmodel_ext 编译提供
        _marlin_kernels = gptqmodel_marlin_kernels
    except ImportError as e:
        _import_error = str(e)


# 每个 qweight 张量的重排结果缓存，按 id 索引（模型权重生命周期内 id 稳定；
# 不能用 tensor 本身当 key——torch 的 __eq__ 是逐元素比较，会破坏 dict 查找）。
_repack_cache: "dict[int, tuple]" = {}

_GPTQ_MARLIN_MIN_THREAD_N = 64
_GPTQ_MARLIN_MAX_PARALLEL = 16


def _get_scale_perms():
    """Marlin scale 重排索引（照搬 GPTQModel marlin.py 的 get_scale_perms）。"""
    scale_perm = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single = []
    for i in range(4):
        scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single


def _permute_scales(s: torch.Tensor, size_k: int, size_n: int, group_size: int) -> torch.Tensor:
    """把 GPTQ layout 的 scales 重排为 Marlin layout（照搬 marlin_permute_scales）。"""
    scale_perm, scale_perm_single = _get_scale_perms()
    if 0 < group_size < size_k:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape((-1, size_n)).contiguous()


def _make_workspace(size_n: int, device: torch.device) -> torch.Tensor:
    max_workspace_size = (size_n // _GPTQ_MARLIN_MIN_THREAD_N) * _GPTQ_MARLIN_MAX_PARALLEL
    return torch.zeros(max_workspace_size, dtype=torch.int, device=device, requires_grad=False)


def _prepare(qweight: torch.Tensor, scales: torch.Tensor, g_size: int):
    """一次性把 GPTQ layout 重排为 Marlin layout；结果按 qweight 缓存。"""
    cached = _repack_cache.get(id(qweight))
    if cached is not None:
        return cached

    device = qweight.device
    size_k = qweight.shape[0] * 8      # 每 int32 沿 K 打包 8 个 int4
    size_n = qweight.shape[1]
    num_bits = 4

    # 对称、无 act-order：g_idx 与其排序索引都是空张量
    empty_g_idx = torch.empty(0, dtype=torch.int, device=device)

    marlin_qweight = _marlin_kernels.gptq_marlin_repack(
        qweight,
        empty_g_idx,      # g_idx_sort_indices：desc_act=False 时为空
        size_k,
        size_n,
        num_bits,
        32,               # pack_dtype_bits：int32 打包
    )
    marlin_scales = _permute_scales(scales, size_k, size_n, g_size)
    workspace = _make_workspace(size_n, device)

    result = (marlin_qweight, marlin_scales, workspace, empty_g_idx)
    key = id(qweight)
    _repack_cache[key] = result
    # qweight 被回收时清除缓存，避免 id 复用导致的错命中
    weakref.finalize(qweight, _repack_cache.pop, key, None)
    return result


def marlin_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    g_size: int,
) -> torch.Tensor:
    """W4A16 GEMM：y = x @ dequant(qweight).T（对称 group 量化）。

    x: (M, K) fp16/bf16；qweight: (K//8, N) int32；scales: (K//g, N) fp16。
    返回 (M, N)，与 x 同 dtype。
    """
    _load_kernels()
    if _marlin_kernels is None:
        raise RuntimeError(
            "gptqmodel_marlin_kernels 未安装/未编译，无法用 Marlin W4A16。"
            f"请先编译 GPTQModel 的 gptqmodel_ext（sm_89）。原始错误：{_import_error}"
        )

    marlin_qweight, marlin_scales, workspace, empty_g_idx = _prepare(qweight, scales, g_size)

    # scales dtype 需与激活一致
    if marlin_scales.dtype != x.dtype:
        marlin_scales = marlin_scales.to(x.dtype)

    size_k = qweight.shape[0] * 8
    size_n = qweight.shape[1]
    empty_zp = torch.empty(0, dtype=torch.int, device=x.device)

    reshaped_x = x.reshape(-1, x.shape[-1])
    out_shape = x.shape[:-1] + (size_n,)

    output = _marlin_kernels.gptq_marlin_gemm(
        reshaped_x,
        marlin_qweight,
        marlin_scales,
        empty_zp,             # weight_zp：对称无零点
        empty_g_idx,          # g_idx
        empty_g_idx,          # g_idx_sort_indices
        workspace,
        4,                    # num_bits
        reshaped_x.shape[0],  # M
        size_n,               # output_size_per_partition
        size_k,               # input_size_per_partition
        True,                 # is_k_full（desc_act=False）
        False,                # has_zp
        False,                # fp32 reduce
    )
    return output.reshape(out_shape)
