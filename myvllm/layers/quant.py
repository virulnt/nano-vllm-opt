"""动态量化辅助函数（无 host 同步，可被 CUDA graph 捕获）。"""
import torch


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """激活 per-token(每行) 动态量化 -> (int8[M,K], scale fp16[M])。"""
    absmax = x.abs().amax(dim=-1)
    scale = (absmax / 127.0).clamp(min=1e-8)
    x_q = (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale.to(torch.float16)


def quant_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """权重 per-output-channel(每行) 量化 -> (int8[N,K], scale fp16[N])。"""
    absmax = w.abs().amax(dim=-1)
    scale = (absmax / 127.0).clamp(min=1e-8)
    w_q = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return w_q, scale.to(torch.float16)
