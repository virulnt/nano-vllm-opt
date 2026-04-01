"""Marlin W4A16 GEMM 薄封装（转调 GPTQModel 7.x 的 Marlin torch.ops）。

复用 GPTQModel 已有的 Marlin kernel，不重写算法。
输入采用 GPTQ 原生 layout（即 GPTQ checkpoint 直接存的格式）：

    qweight: int32, 形状 (K // 8, N)   —— 8 个 int4 沿 K 方向 LSB-first 打包进一个 int32
    scales:  fp16,  形状 (K // g, N)   —— 每 group 每列一个 scale
    x:       fp16/bf16, 形状 (M, K)
    返回 y:  与 x 同 dtype, 形状 (M, N)

约束（对齐量化配置）：对称量化（zero-point 恒为 8，不单独存，权重类型 uint4b8）、
desc_act=False（无 act-order 重排，g_idx 走空张量、is_k_full=True）。

Marlin 要求把 GPTQ layout 的 qweight/scales 重排为 Marlin layout（一次性、
按 qweight 张量缓存），之后每次 forward 直接调 kernel。

GPTQModel 7.x 起，内核不再是 pybind 模块 `gptqmodel_marlin_kernels`，而是注册成
torch.ops（fp16 / bf16 两个独立扩展），且首次使用时才 JIT 编译。编译产物缓存在
`~/.cache/gptqmodel/torch_extensions/`，单个 dtype 首编约 1~2 分钟。想把这笔开销从
第一个 token 上挪走，在服务启动时调 `prewarm(dtype)`。
"""

import os
import weakref

import torch

# 延迟导入：GPTQModel 缺失时给出可诊断的报错，而非 import 期就崩。
_marlin = None
_scalar_types = None
_import_error: str | None = None

def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.lower() not in ("0", "false", "off")


# fp32 累加规约：更准、略慢。跟随 GPTQModel 自身默认（开），
# 可用同名环境变量关掉以回到旧封装的行为。
_USE_FP32_REDUCE = _env_flag("GPTQMODEL_MARLIN_USE_FP32", True)

# atomic add 规约：GPTQModel 注释为"略快但掉精度"，其自身默认关。
# 是否真的更快取决于 shape 与卡，留成旋钮以便实测。
_USE_ATOMICS = _env_flag("MYVLLM_MARLIN_USE_ATOMICS", False)


def _load_kernels():
    global _marlin, _scalar_types, _import_error
    if _marlin is not None or _import_error is not None:
        return
    try:
        from gptqmodel.utils import marlin as marlin_utils
        from gptqmodel.utils.marlin_scalar_type import scalar_types

        _marlin = marlin_utils
        _scalar_types = scalar_types
    except ImportError as e:
        _import_error = str(e)


# 已解析好的 kernel op，按 dtype 缓存。
#
# 这层缓存是性能关键，不是省事：GPTQModel 的 marlin_runtime_available() 约 32us/call，
# 比 decode 时的 GEMM 本身（10~15us）还贵；其 gptq_marlin_gemm() 内部又每次按名字重解析
# op（约 2.6us/call）。Qwen3-4B 每 token 要走 36 层 × 4 次投影 = 144 次调用，这两项
# 摊到每 token 就是 ~5ms，足以吃掉内核本身的全部收益。故可用性检查与 op 解析都只做一次。
_op_cache: "dict[torch.dtype, object]" = {}


def _resolve_op(dtype: torch.dtype):
    """取该 dtype 的 Marlin GEMM op（首次会做可用性检查并触发 JIT 编译）。"""
    op = _op_cache.get(dtype)
    if op is not None:
        return op

    _load_kernels()
    if _marlin is None:
        raise RuntimeError(
            "GPTQModel 未安装，无法用 Marlin W4A16。"
            f"请先 `uv pip install gptqmodel`。原始错误：{_import_error}"
        )
    if not _marlin.marlin_runtime_available(dtype):
        raise RuntimeError(
            f"Marlin torch.ops 扩展（{dtype}）不可用，无法用 W4A16。"
            f"原始错误：{_marlin.marlin_runtime_error(dtype)}"
        )

    # fp16 / bf16 是两个独立扩展，op 名字也不同
    op_name = (
        "gptq_marlin_gemm_bf16" if dtype == torch.bfloat16 else "gptq_marlin_gemm_fp16"
    )
    op = _marlin._marlin_resolve_op(dtype=dtype, op_name=op_name)
    _op_cache[dtype] = op
    return op


def prewarm(dtype: torch.dtype = torch.float16) -> bool:
    """提前把该 dtype 的 Marlin 扩展 JIT 编译好，避免开销砸在第一个 token 上。"""
    _load_kernels()
    if _marlin is None:
        return False
    return _marlin.prewarm_marlin_extension(dtype)


def marlin_available(dtype: torch.dtype = torch.float16) -> bool:
    """Marlin 是否可用（会触发 JIT 编译，故不适合放在热路径里探测）。"""
    _load_kernels()
    return _marlin is not None and _marlin.marlin_runtime_available(dtype)


# 每个 qweight 张量的重排结果缓存，按 (id(qweight), dtype) 索引
# （模型权重生命周期内 id 稳定；不能用 tensor 本身当 key——torch 的 __eq__
# 是逐元素比较，会破坏 dict 查找）。dtype 进 key 是因为 scales 要与激活同 dtype，
# 且 fp16 / bf16 走的是两个不同的 Marlin 扩展。
_repack_cache: "dict[tuple[int, torch.dtype], tuple]" = {}


def _prepare(qweight: torch.Tensor, scales: torch.Tensor, g_size: int, dtype: torch.dtype):
    """一次性把 GPTQ layout 重排为 Marlin layout；结果按 (qweight, dtype) 缓存。

    连同 op 句柄、shape、权重类型 id 一起缓存，让 forward 路径退化成一次 dict 查找
    加一次 op 调用，不再有任何按名字解析或可用性探测。
    """
    key = (id(qweight), dtype)
    cached = _repack_cache.get(key)
    if cached is not None:
        return cached

    op = _resolve_op(dtype)
    device = qweight.device
    size_k = qweight.shape[0] * 8      # 每 int32 沿 K 打包 8 个 int4
    size_n = qweight.shape[1]
    num_bits = 4

    # 对称、无 act-order：g_idx、排序索引、zero-point 都是空张量
    empty_g_idx = _marlin.marlin_make_empty_g_idx(device)
    empty_zp = _marlin.marlin_make_empty_g_idx(device)

    marlin_qweight = _marlin.gptq_marlin_repack(
        qweight.contiguous(),
        perm=empty_g_idx,   # desc_act=False 时为空
        size_k=size_k,
        size_n=size_n,
        num_bits=num_bits,
        dtype=dtype,
    )
    # scales 预先转成激活 dtype，省掉每次 forward 的一次转换分配
    marlin_scales = _marlin.marlin_permute_scales(
        scales.contiguous().to(dtype),
        size_k=size_k,
        size_n=size_n,
        group_size=g_size,
    )
    # 7.x 的 workspace 语义变了：是 threadblock 数量，不再是旧的 n/64*16
    workspace = _marlin.marlin_make_workspace_new(device)

    result = (
        op,
        marlin_qweight,
        marlin_scales,
        workspace,
        empty_g_idx,
        empty_zp,
        size_k,
        size_n,
        _scalar_types.uint4b8.id,   # 4bit 对称 = uint4 带固定 zp 8
    )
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
    (
        op,
        marlin_qweight,
        marlin_scales,
        workspace,
        empty_g_idx,
        empty_zp,
        size_k,
        size_n,
        wtype_id,
    ) = _prepare(qweight, scales, g_size, x.dtype)

    reshaped_x = x.reshape(-1, x.shape[-1])
    out_shape = x.shape[:-1] + (size_n,)

    # 直接调已解析的 op，而非 GPTQModel 的 apply_gptq_marlin_linear —— 后者每次
    # 都要按名字重解析 op，在 decode 的调用频度下不可忽略。参数顺序照搬其实现。
    output = op(
        reshaped_x,
        None,               # c：让 kernel 自己分配输出
        marlin_qweight,
        None,               # b_bias
        marlin_scales,
        None,               # global_scale
        empty_zp,
        empty_g_idx,        # g_idx
        empty_g_idx,        # perm
        workspace,
        wtype_id,
        reshaped_x.shape[0],
        size_n,
        size_k,
        True,               # is_k_full（desc_act=False）
        _USE_ATOMICS,
        _USE_FP32_REDUCE,
        False,              # is_zp_float
    )
    return output.reshape(out_shape)
