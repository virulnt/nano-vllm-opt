"""动态量化入口（无 host 同步，可被 CUDA graph 捕获）。

两条 scale 契约刻意不同，不要合并：

    激活 scale = FP32   每次 forward 动态算，只活在显存里，不落盘
    权重 scale = FP16   离线定好，artifact 里存的就是 FP16

激活 scale 从 FP16 升到 FP32 是 Stage 3 的有意变更：旧实现 `clamp(min=1e-8)` 之后转
FP16，而 1e-8 低于 FP16 的最小非规格数，守卫等于没写——真遇到极小激活时整行会静默变成
NaN/Inf。`int8_gemm()` 的 epilogue 本来就把 a_scale 提升到 FP32 再用，改契约不增加分支。
"""
import torch

# 对称 INT8 的正半幅只在 triton_quant 里定义一次，这里直接复用，避免两处各写一个 127
from myvllm.kernels.triton_quant import SYM_MAX as _SYM_MAX, quant_per_token_triton


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """激活 per-token(每行) 动态量化 -> (int8[..., K], fp32 scale[...])。

    热路径入口：走单 Triton kernel，不再是 PyTorch 算子链。
    """
    return quant_per_token_triton(x)


def quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch 参考实现，仅作数值 oracle 用，不进热路径。

    先 `.float()` 再算 absmax/scale：在 FP16 上直接算，小激活的 absmax/127 会下溢，
    参考实现自己就先坏掉了，拿它对照 Triton 只会得出错误结论。
    """
    x_f32 = x.float()
    absmax = x_f32.abs().amax(dim=-1)
    # 全零行取 scale=1.0（而非某个 epsilon），让整行退化成无害的恒等映射
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _SYM_MAX)
    x_q = (x_f32 / scale[..., None]).round().clamp(-_SYM_MAX, _SYM_MAX).to(torch.int8)
    return x_q, scale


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
