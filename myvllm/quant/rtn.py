"""离线 RTN：用 llm-compressor 导出动态激活 FP8 compressed-tensors 产物。"""

from pathlib import Path
from typing import Any

from myvllm.quant import common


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
        scheme: 引擎量化模式；仅支持 FP8。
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
