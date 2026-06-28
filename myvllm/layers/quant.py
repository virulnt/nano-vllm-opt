"""动态量化入口（无 host 同步，可被 CUDA graph 捕获）。

两条 scale 契约刻意不同，不要合并：

    激活 scale = FP32   每次 forward 动态算，只活在显存里，不落盘
    权重 scale = FP16   离线定好，artifact 里存的就是 FP16

激活 scale 从 FP16 升到 FP32 是 Stage 3 的有意变更：旧实现 `clamp(min=1e-8)` 之后转
FP16，而 1e-8 低于 FP16 的最小非规格数，守卫等于没写——真遇到极小激活时整行会静默变成
NaN/Inf。`int8_gemm()` 的 epilogue 本来就把 a_scale 提升到 FP32 再用，改契约不增加分支。
"""
import torch

# 算子实现的唯一事实源在 operators/；这里只做生产入口的选择与转发。
# 对称 INT8 的正半幅同样只在那边定义一次，避免两处各写一个 127。
from operators.fused_quant import SYM_MAX as _SYM_MAX
from operators.fused_quant.pytorch import quant_per_token_reference as _quant_per_token_reference
from operators.fused_quant.triton import fp8_quant_per_token as _fp8_quant_per_token_triton
from operators.fused_quant.triton import quant_per_token as _quant_per_token_triton

# INT8 激活量化后端。状态放在本模块而不是复用 linear.py 的 producer backend：
# linear.py 已经 import 本模块，反向 import 会成环。由 ModelRunner 在模型构造与
# graph capture 之前统一设置两者，取值域也保持一致（见 Config）。
_INT8_QUANT_BACKEND = "triton"
_FP8_QUANT_BACKEND = "triton"


def set_int8_quant_backend(backend: str) -> None:
    """设置 `quant_per_token` 的执行后端；必须在 graph capture 之前调用。"""
    global _INT8_QUANT_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("INT8 激活量化 backend 必须是 'triton' 或 'cuda'")
    _INT8_QUANT_BACKEND = backend


def get_int8_quant_backend() -> str:
    """返回当前 INT8 激活量化后端。"""
    return _INT8_QUANT_BACKEND


def set_fp8_quant_backend(backend: str) -> None:
    """设置 `fp8_quant_per_token` 的执行后端；必须在 graph capture 之前调用。"""
    global _FP8_QUANT_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("FP8 激活量化 backend 必须是 'triton' 或 'cuda'")
    _FP8_QUANT_BACKEND = backend


def get_fp8_quant_backend() -> str:
    """返回当前 FP8 激活量化后端。"""
    return _FP8_QUANT_BACKEND


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """激活 per-token(每行) 动态 INT8 量化 -> (int8[..., K], fp32 scale[...])。

    热路径入口：走单 kernel，不再是 PyTorch 算子链。后端由
    `Config.w8a8_int8_producer_backend` 选择——两个实现产出逐位相同的对称整数
    payload 与 FP32 scale，不可用时各自显式报错，不互相回退。
    """
    if _INT8_QUANT_BACKEND == "cuda":
        from operators.fused_quant.cuda import quant_per_token as _cuda_impl

        return _cuda_impl(x)
    return _quant_per_token_triton(x)


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """激活 per-token(每行) 动态 FP8 E4M3 量化 -> (float8_e4m3fn[..., K], fp32 scale[...])。

    数值契约见 `operators/fused_quant/triton/per_token_fp8.py`（NaN/Inf/448 饱和边界）；
    后端由 `Config.w8a8_fp8_producer_backend` 选择，两个实现各自对齐同一 oracle。
    """
    if _FP8_QUANT_BACKEND == "cuda":
        from operators.fused_quant.cuda import fp8_quant_per_token as _cuda_impl

        return _cuda_impl(x)
    return _fp8_quant_per_token_triton(x)


def quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch 参考实现，仅作数值 oracle 用，不进热路径。

    转发到 `operators.fused_quant.pytorch`，保留这个名字是为了不改既有调用方。
    """
    return _quant_per_token_reference(x)


def quant_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """权重 per-output-channel(每行) 量化 -> (int8[N,K], fp16 scale[N])。

    权重量化只在加载/导出期做一次，不在热路径上，故保持 PyTorch 实现。scale 的下界取
    FP16 的最小正规数：它落盘就是 FP16，任何更小的下界都会在转换时归零，守卫等于没写
    （与 `myvllm/quant/rtn.py` 里 `_MIN_SCALE` 同源的教训）。
    """
    absmax = w.abs().amax(dim=-1)
    scale = (absmax / _SYM_MAX).clamp(min=torch.finfo(torch.float16).tiny)
    w_q = (w / scale[:, None]).round().clamp(-_SYM_MAX, _SYM_MAX).to(torch.int8)
    return w_q, scale.to(torch.float16)
