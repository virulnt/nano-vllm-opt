"""提供 SmoothQuant 等价变换与 W8 量化的纯函数，仅用于数值 oracle 和对拍。

只有输出由唯一 Linear 组消费的 RMSNorm 可以折叠缩放；正式 W8A8 路径只加载 compressed-tensors 产物，不使用本模块。
"""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

import torch

from myvllm.quant.artifact import (
    CalibrationManifest,
    QuantConfigError,
)
from myvllm.quant.rtn import quant_per_channel

# scale 与 absmax 的下界。LLMC 用的也是 1e-5：低于它的通道本来就没有信息量，
# 再往下取只会让 1/w 把噪声放大成主导项。
DEFAULT_EPS = 1e-5

# 每层可量化的 HF Linear（相对 `model.layers.<i>.` 的后缀）
QUANTIZED_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# 两组"norm -> 共享输入的 Linear"折叠对
SMOOTH_GROUPS = {
    "attn": (
        "input_layernorm",
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ),
    "mlp": ("post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj")),
}

# fold 假设 RMSNorm 输出为 `x_hat * gamma`。Qwen3.5 等 `(1 + gamma)` 参数化的 norm 做 `gamma /= s`
# 会静默破坏等价性，因此只放行已确认乘 gamma 且层命名匹配 SMOOTH_GROUPS 的模型
# （transformers 5.10.1 的 Qwen3RMSNorm / LlamaRMSNorm）。
FOLDABLE_MODEL_TYPES = ("qwen3", "llama")


# --- 纯函数 --------------------------------------------------------------------


def check_foldable_model_type(model_type: object) -> None:
    """拒绝 RMSNorm 参数化不是 `x_hat * gamma` 的模型。"""
    if model_type not in FOLDABLE_MODEL_TYPES:
        raise QuantConfigError(
            f"SmoothQuant fold 只支持 model_type {FOLDABLE_MODEL_TYPES}，实际是 {model_type!r}"
        )


def _check_1d_finite(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 1:
        raise QuantConfigError(f"{name} 必须是一维张量，实际 shape={tuple(tensor.shape)}")
    value = tensor.detach().to(torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise QuantConfigError(f"{name} 含非有限值，上游统计已经损坏，拒绝继续")
    return value


def compute_smooth_scale(
    act_absmax: torch.Tensor,
    weight_absmax: torch.Tensor,
    alpha: float,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """SmoothQuant 的逐输入通道缩放 `s_j = act_j^alpha / weight_j^(1-alpha)`。

    全程 FP32：BF16 只有 8 位尾数，先取幂再相除会把舍入误差放大后永久烙进权重。

    与本地 llm-compressor 0.12.0 的指数公式一致：激活使用 ``alpha``，权重使用
    ``1-alpha``。llm-compressor 另外把权重动态范围乘以 2；这只给整组 scale 引入统一
    常数，不改变组内逐通道形状。
    """
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise QuantConfigError(f"alpha 必须是数值，实际是 {alpha!r}")
    alpha = float(alpha)
    if not (alpha >= 0.0) or not (alpha <= 1.0):  # 顺带拦住 NaN
        raise QuantConfigError(f"alpha 必须落在 [0, 1]，实际是 {alpha!r}")
    act = _check_1d_finite("act_absmax", act_absmax)
    weight = _check_1d_finite("weight_absmax", weight_absmax)
    if act.shape != weight.shape:
        raise QuantConfigError(f"act_absmax 与 weight_absmax 长度不一致：{tuple(act.shape)} vs {tuple(weight.shape)}")
    act = act.clamp(min=eps)
    weight = weight.clamp(min=eps)
    return (act.pow(alpha) / weight.pow(1.0 - alpha)).clamp(min=eps)


def recover_reference_scale(source_norm: torch.Tensor, reference_norm: torch.Tensor) -> torch.Tensor:
    """从一对折叠前后的 RMSNorm 权重恢复逐通道 scale。"""
    if source_norm.ndim != 1 or reference_norm.shape != source_norm.shape:
        raise ValueError(
            "源与参考 RMSNorm 权重必须是相同形状的一维张量："
            f"{tuple(source_norm.shape)} vs {tuple(reference_norm.shape)}"
        )
    scale = source_norm.float() / reference_norm.float()
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("从参考 RMSNorm 恢复出的 scale 必须全部有限且为正")
    return scale


def compute_group_weight_absmax(weights: Iterable[torch.Tensor]) -> torch.Tensor:
    """一组共享输入的 Linear 的逐输入列 absmax，形状 `[K]`。

    必须先合并整组再取 max：q/k/v 吃的是同一份激活，只能共享同一个 s。分别算会得到
    三个不同的 s，而 norm 只有一个 gamma 可以吸收，等价性立刻破裂。
    """
    absmax = None
    for index, weight in enumerate(weights):
        if weight.ndim != 2:
            raise QuantConfigError(f"weights[{index}] 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}")
        current = weight.detach().to(torch.float32).abs().amax(dim=0)
        if absmax is None:
            absmax = current
        elif absmax.shape != current.shape:
            raise QuantConfigError(f"同组 Linear 的输入维不一致：{absmax.shape[0]} vs {current.shape[0]}")
        else:
            absmax = torch.maximum(absmax, current)
    if absmax is None:
        raise QuantConfigError("weights 不能为空：没有权重就没有可共享的 scale")
    return absmax


@torch.no_grad()
def fold_rmsnorm_linears(
    norm_weight: torch.Tensor,
    linear_weights: Sequence[torch.Tensor],
    scale: torch.Tensor,
) -> None:
    """就地执行 `gamma /= s` 与 `W[:, j] *= s[j]`，保持各自原 dtype。

    就地是有意的：Qwen3-4B 的一层权重就有上亿个元素，导出侧不该为一次对角缩放再留一份
    副本。计算走 FP32、写回原 dtype，避免 BF16 上"先乘后除"把有效位磨掉。
    """
    if norm_weight.ndim != 1:
        raise QuantConfigError(f"norm_weight 必须是一维，实际 shape={tuple(norm_weight.shape)}")
    scale32 = _check_1d_finite("scale", scale)
    if scale32.shape != norm_weight.shape:
        raise QuantConfigError(f"scale 与 norm_weight 长度不一致：{scale32.shape[0]} vs {norm_weight.shape[0]}")
    if not bool((scale32 > 0).all()):
        # 负值会翻转符号、0 会让 gamma 变成 inf，两者都会静默毁掉整列
        raise QuantConfigError("scale 必须逐元素为正")
    for index, weight in enumerate(linear_weights):
        if weight.ndim != 2 or weight.shape[1] != norm_weight.shape[0]:
            raise QuantConfigError(
                f"linear_weights[{index}] 的输入维必须等于 norm_weight 长度："
                f"shape={tuple(weight.shape)}，期望 [*, {norm_weight.shape[0]}]"
            )

    norm_weight.copy_((norm_weight.detach().to(torch.float32) / scale32).to(norm_weight.dtype))
    for weight in linear_weights:
        weight.copy_((weight.detach().to(torch.float32) * scale32[None, :]).to(weight.dtype))


def quantize_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """per-output-channel 对称 W8：返回 `(int8 [N,K], fp16 scale [N])`。

    复用离线 RTN helper，取整与返回使用同一个 FP16 scale；不接入引擎加载路径。
    """
    if weight.ndim != 2:
        raise QuantConfigError(f"weight 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}")
    return quant_per_channel(weight)


def build_calibration_manifest(
    *,
    method: str,
    alpha: float | None,
    dataset_name: str,
    dataset_fingerprint: str,
    num_samples: int,
    seq_len: int,
    seed: int,
    source_model: str,
    source_revision: str,
    created_at: str | None = None,
) -> CalibrationManifest:
    """组装 `calibration_manifest.json`，让一次校准可以被原样回放。"""
    return CalibrationManifest(
        method=method,
        alpha=None if alpha is None else float(alpha),
        dataset_name=dataset_name,
        dataset_fingerprint=dataset_fingerprint,
        num_samples=num_samples,
        seq_len=seq_len,
        seed=seed,
        source_model=source_model,
        source_revision=source_revision,
        created_at=created_at or datetime.now(UTC).isoformat(timespec="seconds"),
    )
