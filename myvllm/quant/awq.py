"""离线 AWQ W4A16 公共接口；只导出 compressed-tensors，不接入本项目推理引擎。

激活统计、通道缩放搜索与权重量化复用 llm-compressor；本模块只校验边界并组装 recipe。
可选工具链在执行时导入。调用方负责加载 HF 模型及准备预分词校准集。
"""

from pathlib import Path
from typing import Any

from myvllm.quant.artifact import check_integer
from myvllm.quant.common import check_output_dir, quantization_ignore

# 离线可导出不代表引擎可加载，不能扩展 common.SCHEMES 或运行时执行方案表。
_AWQ_SCHEMES = {"w4a16": "W4A16", "w4a16_asym": "W4A16_ASYM"}
_MODEL_TYPES = ("llama", "qwen3", "qwen3_5")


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
    if model_type not in _MODEL_TYPES:
        raise ValueError(f"AWQ 只支持 model_type {_MODEL_TYPES}，实际为 {model_type!r}")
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
    required_ignores = quantization_ignore(model_type)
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
