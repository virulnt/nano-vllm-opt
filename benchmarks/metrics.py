"""评测纯计算函数：Recovery 家族与 KL/top-1。无 CUDA 依赖，可单测。"""
import math

import torch


def parse_metric_key(scores: dict, metric_filter: str) -> float:
    """从 lm-eval 结果取 'metric,filter' 键（如 'acc_norm,none'）。"""
    if metric_filter not in scores:
        raise KeyError(f"缺少指标键 {metric_filter!r}，现有键：{sorted(scores)}")
    return float(scores[metric_filter])


def recovery_pct(fp16: float, w8a8: float) -> float:
    """Recovery% = 100 × W8A8/FP16；FP16 为 0 无意义，返回 nan。"""
    if fp16 == 0.0:
        return float("nan")
    return 100.0 * w8a8 / fp16


def abs_delta(fp16: float, w8a8: float) -> float:
    """绝对分数差，负值表示退化。"""
    return w8a8 - fp16


def macro_recovery(pairs: list[tuple[float, float]]) -> float:
    """各任务 Recovery% 的算术平均，跳过 nan。"""
    vals = [recovery_pct(f, w) for f, w in pairs]
    finite = [v for v in vals if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else float("nan")


def worst_task_recovery(pairs: list[tuple[float, float]]) -> float:
    """最差任务 Recovery%。"""
    vals = [recovery_pct(f, w) for f, w in pairs]
    finite = [v for v in vals if math.isfinite(v)]
    return min(finite) if finite else float("nan")


def kl_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """逐位置 KL(P‖Q)。输入 [N,V] logits（fp16 可），fp32 内部计算，返回 [N]。"""
    p = torch.log_softmax(p_logits.float(), dim=-1)
    q = torch.log_softmax(q_logits.float(), dim=-1)
    return (p.exp() * (p - q)).sum(dim=-1)


def top1_agreement(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """top-1 预测 token 一致率。"""
    return float((p_logits.argmax(-1) == q_logits.argmax(-1)).float().mean())
