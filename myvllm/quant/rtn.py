"""离线 RTN：llm-compressor 正式导出接口，以及独立的 INT8 数值 oracle。

`quantize_rtn` / `run_rtn` 用 QuantizationModifier 导出 compressed-tensors；FP8 主线无需校准数据，
激活使用动态 per-token scale。它们不调用下方的自研 INT8 纯函数。

`quant_per_channel` 仅作数值 oracle，不接入引擎加载路径。它使用 ``absmax / 127`` 与 [-127, 127]，
compressed-tensors 使用 ``absmax / 127.5`` 与 [-128, 127]，两者不能逐位对拍。
"""

from pathlib import Path
from typing import Any

import torch

from myvllm.quant import common

# FP16 最小正 subnormal。下界取它而不是最小正规数 6.1e-5：后者会把 absmax < 127 * 6.1e-5
# 的行的 scale 抬高，可用码值随之变少；subnormal 仍然能被 FP16 精确表示，不会归零。
_FP16_MIN_SUBNORMAL = 2.0**-24


def _fp16_scale_ceil(scale: torch.Tensor) -> torch.Tensor:
    """把 FP32 scale 舍入为不小于原值的最近 FP16，供取整与落盘共用。

    取整必须使用落盘后的 FP16 scale，否则反量化端看到的 scale 与取整时不同，码值不再是
    最近点。向上舍入保证 ``|w| / scale <= qmax``，FP16 舍入不会引入截断。
    """
    scale = scale.clamp(min=_FP16_MIN_SUBNORMAL)
    rounded = scale.to(torch.float16)
    # 正 FP16 的位模式随数值单调递增，加一即为下一个可表示值。
    below = (rounded.float() < scale).to(torch.int16)
    rounded = (rounded.view(torch.int16) + below).view(torch.float16)
    if not bool(torch.isfinite(rounded).all()):
        raise ValueError("权重 absmax 过大，scale 超出 FP16 可表示范围")
    return rounded


def quant_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """离线 per-output-channel INT8 RTN，返回 int8 [N, K] 与 FP16 scale [N]。"""
    if w.ndim != 2 or not w.is_floating_point() or not bool(torch.isfinite(w).all()):
        raise ValueError("权重必须是有限的二维浮点张量")
    weight = w.detach().float()
    scale = _fp16_scale_ceil(weight.abs().amax(dim=-1) / 127.0)
    payload = (weight / scale.float()[:, None]).round().clamp(-127, 127).to(torch.int8)
    return payload, scale


def quantize_rtn(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    scheme: str = "w8a8_fp8",
    ignore: list[str] | tuple[str, ...] = ("lm_head",),
) -> Any:
    """对已加载模型做无校准 RTN，写出标准 compressed-tensors。

    Args:
        model: 调用方持有的模型，oneshot 会原地修改参数。
        tokenizer: 与模型匹配的 tokenizer，随产物保存。
        output_dir: 不存在或为空的输出目录。
        scheme: 引擎量化模式；默认 FP8，也支持显式 INT8 RTN。
        ignore: 不量化的模块名或正则，必须包含 `lm_head`；Qwen3.5 调用方还须排除视觉塔与 MTP。

    Returns:
        oneshot 返回的量化模型。

    Raises:
        ValueError: 方案、ignore 或输出目录不合法。
        ImportError: 缺少 llmcompressor；不降级为自研 oracle。
    """
    if scheme not in common.SCHEMES:
        raise ValueError(f"RTN 只支持 {tuple(common.SCHEMES)}，实际为 {scheme!r}")
    if "lm_head" not in ignore:
        raise ValueError("lm_head 不量化，ignore 必须包含 'lm_head'")
    output = common.check_output_dir(output_dir)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    recipe = QuantizationModifier(targets="Linear", scheme=common.SCHEMES[scheme], ignore=list(ignore))
    # 权重 observer 只看权重；激活 scale 在推理时计算，不得为此加载数据集或执行校准 forward。
    return oneshot(model=model, tokenizer=tokenizer, recipe=recipe, output_dir=str(output))


def run_rtn(source: str | Path, output: str | Path, *, scheme: str = "w8a8_fp8") -> None:
    """从本地 HF checkpoint 生成 RTN 产物与 artifact manifest，不创建校准记录。

    模型按原架构加载并原地量化，Qwen3.5 保持 `model.language_model.*`；输出非空或架构不受支持时
    在加载权重前报 ValueError。缺少可选工具链时显式报 ImportError，不加载 datasets。
    """
    if scheme not in common.SCHEMES:
        raise ValueError(f"RTN 只支持 {tuple(common.SCHEMES)}，实际为 {scheme!r}")
    source, output = Path(source).expanduser(), common.check_output_dir(output)
    model_type = common.read_model_type(source)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(source))
    model = common.load_model(source, model_type)
    print(f"[rtn] {source} → {output}：{scheme}，无平滑、无校准", flush=True)
    quantize_rtn(model, tokenizer, output, scheme=scheme, ignore=common.quantization_ignore(model_type))
    common.drop_non_linear_ignores(output, model)
    # 先定稿 config，再哈希所有产物文件；无校准流程不伪造 calibration_manifest。
    common.write_artifact_manifest(output, str(source.resolve()), common.checkpoint_digest(source), scheme, method="rtn")
    print(f"[rtn] 写出 {output}", flush=True)
