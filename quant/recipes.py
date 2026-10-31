"""对已加载模型应用 llm-compressor 配方。W8A8 使用 RTN 或 GPTQ，W4A16 使用 AWQ。"""

from pathlib import Path
from typing import Any

from quant.manifest import check_integer

# 引擎 `Config.quantization` 名称 -> llm-compressor 预设。权重为 per-channel 静态对称、
# 激活为动态 per-token 对称，与 `compressed_tensors.py` 接受的 float-quantized 一致。
SCHEMES = {"w8a8_fp8": "FP8_DYNAMIC"}

_IGNORE_BY_MODEL_TYPE = {
    "qwen3_5": ("lm_head", r"re:model\.visual\..*", r"re:model\.mtp\..*"),
    "qwen3": ("lm_head",),
    "llama": ("lm_head",),
}


def quantization_ignore(model_type: str) -> list[str]:
    """返回该架构不量化的模块名或 `re:` 正则。"""
    if model_type not in _IGNORE_BY_MODEL_TYPE:
        raise ValueError(f"离线量化不支持 model_type {model_type!r}")
    return list(_IGNORE_BY_MODEL_TYPE[model_type])


def check_output_dir(output_dir: str | Path) -> Path:
    """返回展开的输出路径；非空目录或已有普通文件一律拒绝，不删除或覆盖任何内容。"""
    output = Path(output_dir).expanduser()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"输出目录非空或不是目录，拒绝覆盖：{output}")
    return output


def quantize_rtn(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    scheme: str = "w8a8_fp8",
    ignore: list[str] | tuple[str, ...] = ("lm_head",),
) -> Any:
    """无校准 RTN 原地修改已加载的模型，保留 lm_head 的浮点权重。"""
    if scheme not in SCHEMES:
        raise ValueError(f"RTN 只支持 {tuple(SCHEMES)}，实际为 {scheme!r}")
    if "lm_head" not in ignore:
        raise ValueError("lm_head 不量化，ignore 必须包含 'lm_head'")
    output = check_output_dir(output_dir)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    recipe = QuantizationModifier(targets="Linear", scheme=SCHEMES[scheme], ignore=list(ignore))
    # 权重 observer 只看权重；激活 scale 在推理时计算，不得为此加载数据集或执行校准 forward。
    return oneshot(model=model, tokenizer=tokenizer, recipe=recipe, output_dir=str(output))


def quantize_gptq(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str | Path,
    max_seq_length: int,
    *,
    scheme: str = "w8a8_fp8",
    ignore: list[str] | tuple[str, ...] = ("lm_head",),
    smoothing_strength: float | None = None,
    batch_size: int | None = None,
) -> Any:
    """对已加载模型运行 GPTQ，可选先应用 SmoothQuant。

    Args:
        model: 调用方持有的模型；上游会原地修改其参数。
        tokenizer: 与模型及校准数据匹配的 tokenizer。
        dataset: 带长度的非空校准集；原样交给 oneshot，不重新分词或采样。
        output_dir: 不存在或为空的输出目录，写出标准 compressed-tensors。
        max_seq_length: 正整数校准序列长度。
        scheme: `SCHEMES` 的键，即引擎 `Config.quantization` 的取值。
        ignore: 不量化的模块名或 `re:` 正则，必须包含 `lm_head`。
        smoothing_strength: None 表示不平滑，否则先执行强度在 [0, 1] 内的 SmoothQuant。
        batch_size: 正整数或 None；None 保持上游默认值，不显式覆盖。

    Returns:
        oneshot 返回的量化模型。

    Raises:
        ValueError: 不支持的方案、非法校准参数或非空输出目录。
        ImportError: 执行时缺少 llmcompressor；不降级为 RTN。
    """
    if scheme not in SCHEMES:
        raise ValueError(f"GPTQ 只支持 {tuple(SCHEMES)}，实际为 {scheme!r}")
    if "lm_head" not in ignore:
        raise ValueError("lm_head 不量化，ignore 必须包含 'lm_head'")
    check_integer("max_seq_length", max_seq_length, ValueError, minimum=1)
    if len(dataset) == 0:
        raise ValueError("GPTQ 校准集不能为空")
    if batch_size is not None:
        check_integer("batch_size", batch_size, ValueError, minimum=1)
    if smoothing_strength is not None and (
        isinstance(smoothing_strength, bool)
        or not isinstance(smoothing_strength, (int, float))
        or not 0.0 <= smoothing_strength <= 1.0
    ):
        raise ValueError("smoothing_strength 必须在 [0, 1] 内或为 None")
    output = check_output_dir(output_dir)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier

    modifier = GPTQModifier(targets="Linear", scheme=SCHEMES[scheme], ignore=list(ignore))
    recipe = modifier
    if smoothing_strength is not None:
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier

        recipe = [SmoothQuantModifier(smoothing_strength=smoothing_strength), modifier]

    kwargs = {} if batch_size is None else {"batch_size": batch_size}
    return oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        recipe=recipe,
        num_calibration_samples=len(dataset),
        max_seq_length=max_seq_length,
        output_dir=str(output),
        **kwargs,
    )


_AWQ_SCHEMES = {"w4a16": "W4A16", "w4a16_asym": "W4A16_ASYM"}


def _resolve_mappings(model: Any, model_type: str) -> list[Any]:
    from llmcompressor.modifiers.transform.awq.dynamic_mappings import AWQ_DYNAMIC_MAPPING_REGISTRY
    from llmcompressor.modifiers.transform.awq.mappings import AWQ_MAPPING_REGISTRY

    name = type(model).__name__
    if name in AWQ_DYNAMIC_MAPPING_REGISTRY:
        mappings = AWQ_DYNAMIC_MAPPING_REGISTRY[name](model)
    else:
        mappings = AWQ_MAPPING_REGISTRY.get(name)
    if not mappings:
        raise ValueError(f"{name} 没有可用的上游 AWQ 映射；请安装支持该架构的 llmcompressor，不使用默认映射")

    if model_type == "qwen3_5":
        from compressed_tensors.registry import standardize_lookup_name
        from llmcompressor.modeling.offset_norm import NormCalibrationModule

        registered = set(NormCalibrationModule.registered_names()) | set(NormCalibrationModule.registered_aliases())
        if standardize_lookup_name("Qwen3_5RMSNorm") not in registered:
            raise ValueError("llmcompressor 缺少 Qwen3.5 offset RMSNorm 校准适配，不能安全执行 AWQ")
    return mappings


def quantize_awq(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str | Path,
    max_seq_length: int,
    *,
    scheme: str = "w4a16",
    ignore: list[str] | tuple[str, ...] | None = None,
    batch_size: int | None = None,
    duo_scaling: bool | str = True,
    n_grid: int = 20,
) -> Any:
    """对已加载 HF 模型运行 AWQ，写出离线 W4A16 产物。

    Args:
        model: Llama / Qwen3 / Qwen3.5 HF 模型；oneshot 会原地修改其参数。
            上游须显式注册该模型类的 AWQ 映射；Qwen3.5 还须注册 offset RMSNorm 适配。
        tokenizer: 与模型及校准集匹配的 tokenizer，随产物保存。
        dataset: 带长度的非空预分词校准集；原样交给 oneshot，不重新分词或采样。
        output_dir: 不存在或为空的输出目录，写出标准 compressed-tensors。
            此产物不受本项目引擎支持，不生成引擎 artifact manifest。
        max_seq_length: 正整数校准序列长度。
        scheme: `w4a16` 为对称 INT4，`w4a16_asym` 为非对称 INT4；
            均使用上游 group-128 预设，激活保持浮点，不改变 KV 格式。
        ignore: 不量化模块名或正则；None 使用架构默认值。显式值必须保留
            `lm_head`，Qwen3.5 还须保留视觉塔和 MTP 的默认排除项。
        batch_size: 正整数或 None；None 保留上游默认值。
        duo_scaling: True 同时使用激活与权重统计，False 仅用激活，`both` 搜索两者。
        n_grid: AWQ 缩放搜索的网格点数；duo_scaling 为 True / False / `both`
            时分别至少为 3 / 2 / 4，避免退化搜索或上游网格归一化除零。

    Returns:
        oneshot 返回的量化模型。

    Raises:
        ValueError: 参数、输出目录、模型架构或上游适配不合法。
        ImportError: 缺少可选量化工具链或所需的上游 API；不降级为 RTN。
    """
    if scheme not in _AWQ_SCHEMES:
        raise ValueError(f"AWQ 只支持 {tuple(_AWQ_SCHEMES)}，实际为 {scheme!r}")
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    required_ignores = quantization_ignore(model_type)
    check_integer("max_seq_length", max_seq_length, ValueError, minimum=1)
    check_integer("n_grid", n_grid, ValueError, minimum=1)
    if batch_size is not None:
        check_integer("batch_size", batch_size, ValueError, minimum=1)
    if not isinstance(duo_scaling, bool) and not (isinstance(duo_scaling, str) and duo_scaling == "both"):
        raise ValueError("duo_scaling 必须为 bool 或 'both'")
    # 上游 True 分支预留一个恒等缩放点，both 将网格对半分；每组需至少两个搜索点。
    minimum_grid = 4 if duo_scaling == "both" else (3 if duo_scaling else 2)
    if n_grid < minimum_grid:
        raise ValueError(f"duo_scaling={duo_scaling!r} 时 n_grid 必须至少为 {minimum_grid}")
    if len(dataset) == 0:
        raise ValueError("AWQ 校准集不能为空")
    ignore = required_ignores if ignore is None else ignore
    if not isinstance(ignore, (list, tuple)) or any(not isinstance(name, str) or not name.strip() for name in ignore):
        raise ValueError("ignore 必须为非空模块名或正则组成的 list / tuple")
    if not set(required_ignores).issubset(ignore):
        raise ValueError(f"ignore 必须保留架构默认排除项 {required_ignores}")
    output = check_output_dir(output_dir)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier

    mappings = _resolve_mappings(model, model_type)
    recipe = [
        AWQModifier(mappings=mappings, duo_scaling=duo_scaling, n_grid=n_grid),
        QuantizationModifier(targets="Linear", scheme=_AWQ_SCHEMES[scheme], ignore=list(ignore)),
    ]
    kwargs = {} if batch_size is None else {"batch_size": batch_size}
    return oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        recipe=recipe,
        num_calibration_samples=len(dataset),
        max_seq_length=max_seq_length,
        output_dir=str(output),
        **kwargs,
    )
