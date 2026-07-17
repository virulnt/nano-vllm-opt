"""引擎启动前的配置解析、准入检查与依赖探测。"""

import json
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from myvllm.engine.kv.quant import (
    CANONICAL_KVCACHE_DTYPES,
    KVQuantMode,
    get_kv_quant_mode,
    normalize_kvcache_dtype,
)
from myvllm.quant.scheme import FORMAT_TO_EXECUTION_PLAN

if TYPE_CHECKING:
    from myvllm.config import Config

logger = logging.getLogger("myvllm.config")


def _cuda_gdn_decode_frontend_error(config: "Config") -> str | None:
    """返回 CUDA GDN decode frontend 的静态能力矩阵拒绝原因。

    只判断配置期就能确定的模型、几何与 dtype；GPU 架构由 ModelRunner 检查，实际张量
    契约由 native wrapper 检查。三层各查各的，不互相假定对方已经查过。
    """
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "CUDA GDN decode frontend 只支持 Qwen3.5 text-only"
    if config.tensor_parallel_size != 1:
        return "CUDA GDN decode frontend 只支持 tensor_parallel_size=1"
    geometry = (
        getattr(config.hf_config, "linear_num_key_heads", None),
        getattr(config.hf_config, "linear_num_value_heads", None),
        getattr(config.hf_config, "linear_key_head_dim", None),
        getattr(config.hf_config, "linear_value_head_dim", None),
        getattr(config.hf_config, "linear_conv_kernel_dim", None),
    )
    if geometry != (16, 32, 128, 128, 4):
        return (
            "CUDA GDN decode frontend v1 要求 linear key/value heads、key/value head dim 与 conv "
            f"kernel 宽度为 16/32/128/128/4，当前 {geometry}"
        )
    if getattr(config.hf_config, "dtype", None) is not torch.bfloat16:
        return (
            "CUDA GDN decode frontend v1 只支持 BF16 activation 与 conv state，当前 "
            f"{getattr(config.hf_config, 'dtype', None)}"
        )
    return None


def _cuda_gdn_decode_core_error(config: "Config") -> str | None:
    """CUDA GDN decode core 的静态能力矩阵拒绝原因；与 frontend 共用几何/dtype 判定。

    必须在 frontend 的 auto 解析写回之后调用：core 消费 packed conv 输出，frontend 不是
    "cuda" 时没有生产意义，显式拒绝而不是内部再拼一份 packed buffer。
    """
    frontend_error = _cuda_gdn_decode_frontend_error(config)
    if frontend_error:
        return frontend_error.replace("CUDA GDN decode frontend", "CUDA GDN decode core", 1)
    if config.gdn_decode_frontend_backend != "cuda":
        return "gdn_decode_core_backend='cuda' 要求 gdn_decode_frontend_backend='cuda'（core 消费 packed conv 输出）"
    return None


def _cuda_decode_qkv_preprocess_error(config: "Config") -> str | None:
    """返回 CUDA decode QK 融合的静态能力矩阵拒绝原因。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3ForCausalLM" not in architectures:
        return "CUDA decode QK preprocess 只支持 Qwen3ForCausalLM"
    mode = get_kv_quant_mode(config.kvcache_dtype)
    if mode not in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        return "CUDA decode QK preprocess 只支持 INT8/FP8 per-token-head KV"
    if config.tensor_parallel_size != 1:
        return "CUDA decode QK preprocess 只支持 tensor_parallel_size=1"
    if config.kvcache_block_size != 16:
        return "CUDA decode QK preprocess v1 要求 kvcache_block_size=16"
    geometry = (
        getattr(config.hf_config, "num_attention_heads", None),
        getattr(config.hf_config, "num_key_value_heads", None),
        getattr(config.hf_config, "head_dim", None),
    )
    if geometry != (32, 8, 128):
        return f"CUDA decode QK preprocess v1 要求 Q/KV heads/head_dim=32/8/128，当前 {geometry}"
    if getattr(config.hf_config, "attention_bias", True):
        return "CUDA decode QK preprocess 不支持 QKV bias"
    if getattr(config.hf_config, "dtype", None) not in (
        None,
        "float16",
        "bfloat16",
        torch.float16,
        torch.bfloat16,
    ):
        return "CUDA decode QK preprocess 只支持 FP16/BF16 model dtype"
    rope_scaling = getattr(config.hf_config, "rope_scaling", None)
    if rope_scaling and (
        rope_scaling.get("rope_type", "default") != "default" or set(rope_scaling) - {"rope_type", "rope_theta"}
    ):
        return "CUDA decode QK preprocess v1 不支持 rope_scaling/YaRN"
    if config.attention_backend not in ("triton", "cuda"):
        return "CUDA decode QK preprocess consumer 只支持 triton/cuda"
    return None


# 输入别名只在 Config 边界存在；下游与解析结果只看到 canonical plan。
_OPERATOR_BACKEND_ALIASES = {"cuda": "cutlass"}

# ``hybrid_state_host_bytes=None`` 在默认 Qwen3.5 路径上解析成的 pinned-host 预算。
# 取 README 表 2 的实测值：2 GiB 约容纳 41 份 Qwen3.5-4B 检查点（每份 49.5 MiB）。
HYBRID_STATE_HOST_BYTES_AUTO = 2 * 2**30
# ``hybrid_swap_host_bytes=None`` 在 hybrid_swap 生效时解析成的 pinned-host 预算（README 表 3）。
HYBRID_SWAP_HOST_BYTES_AUTO = 2 * 2**30


def _auto_hybrid_state_host_error(config: "Config") -> str | None:
    """返回默认路径不能带 GDN checkpoint CPU 层的原因；None 表示可以。

    条件与下方能力矩阵对显式 ``hybrid_state_host_bytes`` 的要求一致：auto 只是在这些
    前置条件都成立时才填预算，显式值不满足时仍由能力矩阵报错。
    """
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "GDN checkpoint CPU 层只支持 Qwen3.5 text-only"
    if not config.enable_prefix_cache:
        return "GDN checkpoint CPU 层要求 enable_prefix_cache=True"
    return None


def _auto_hybrid_swap_error(config: "Config") -> str | None:
    """返回默认路径不能用 hybrid_swap 恢复抢占的原因；None 表示可以。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "hybrid_swap 仅支持 Qwen3.5 text-only"
    return None


# GEMM 与 producer 字段只在对应 quantization 下才由预设填成非 Triton 值，避免
# 普通 FP16 模型违反这些字段的量化作用域断言。
_OPERATOR_BACKEND_DEFAULTS = {
    "triton": {
        "attention_backend": "triton",
        "w8a8_int8_producer_backend": "triton",
        "w8a8_fp8_producer_backend": "triton",
        "w8a8_int8_gemm_backend": "triton",
        "w8a8_fp8_gemm_backend": "auto_probe",
    },
    # 性能预设使用原生 attention/producer 与 CUTLASS GEMM；手写 CUDA GEMM
    # 仍可由对应显式子字段选择，用作数值对拍基线。
    "cutlass": {
        "attention_backend": "cuda",
        "w8a8_int8_producer_backend": "cuda",
        "w8a8_fp8_producer_backend": "cuda",
        "w8a8_int8_gemm_backend": "cutlass",
        "w8a8_fp8_gemm_backend": "cutlass",
    },
}

# 仅在对应 quantization 下才由主开关填值的字段。
_QUANT_SCOPED_BACKEND_FIELDS = {
    "w8a8_int8_producer_backend": "w8a8_int8",
    "w8a8_int8_gemm_backend": "w8a8_int8",
    "w8a8_fp8_producer_backend": "w8a8_fp8",
    "w8a8_fp8_gemm_backend": "w8a8_fp8",
}


def _resolve_operator_backend(config: "Config") -> None:
    """规范化预设并填充未显式指定的后端子字段。

    显式传入的子字段一律优先——这正是子字段默认值取 ``None`` 而不是 ``"triton"``
    的原因：用 ``"triton"`` 作默认就无法区分"用户显式要 Triton"和"用户没传"，
    `operator_backend="cutlass"` 会静默覆盖前者，这正是本项目禁止的 silent fallback。
    """
    requested_backend = config.operator_backend
    config.operator_backend = _OPERATOR_BACKEND_ALIASES.get(requested_backend, requested_backend)
    if config.operator_backend not in _OPERATOR_BACKEND_DEFAULTS:
        raise ValueError(f"operator_backend 必须是 'triton'、'cutlass' 或输入别名 'cuda'，实际 {requested_backend!r}")
    defaults = _OPERATOR_BACKEND_DEFAULTS[config.operator_backend]
    triton_defaults = _OPERATOR_BACKEND_DEFAULTS["triton"]

    resolved: dict[str, str] = {}
    for name, value in defaults.items():
        if getattr(config, name) is not None:
            continue  # 显式传入优先，主开关不覆盖
        required = _QUANT_SCOPED_BACKEND_FIELDS.get(name)
        if required is not None and config.quantization != required:
            # 该字段在当前 quantization 下不生效，保持历史默认，避免触发
            # "非默认值必须搭配对应 quantization" 的断言。
            setattr(config, name, triton_defaults[name])
            continue
        setattr(config, name, value)
        resolved[name] = value

    if config.operator_backend != "triton":
        logger.info(
            "operator_backend=%r%s 解析为 %s（未列出的字段为显式传入或不适用于 quantization=%r）",
            config.operator_backend,
            f"（由 {requested_backend!r} 规范化）" if requested_backend != config.operator_backend else "",
            resolved,
            config.quantization,
        )


def run_preflight(
    config: "Config",
    *,
    auto_config_loader: Callable[[str], Any],
    artifact_inspector: Callable[..., Any],
) -> None:
    """完成引擎启动前的 Config 解析与准入检查。

    Args:
        config: 待原地规范化的引擎配置。
        auto_config_loader: 加载 Hugging Face 模型配置的函数。
        artifact_inspector: 校验 compressed-tensors 产物的函数。
    """
    assert os.path.isdir(config.model)
    # 2 的幂且 >= 16：16 是 vLLM 上游默认粒度与 Triton tile 对齐下界，
    # 2 的幂是 BLOCK_N = min(64, block_size) 动态推导与 warp 对齐的前提。
    assert config.kvcache_block_size >= 16 and (config.kvcache_block_size & (config.kvcache_block_size - 1)) == 0
    # 别名先规范化再断言：下游一律按规范名或 KVQuantMode 判路径，
    # 不再有第二处知道 "int8" 这个历史名字。
    canonical = normalize_kvcache_dtype(config.kvcache_dtype)
    if canonical != config.kvcache_dtype:
        logger.info("kvcache_dtype %r 规范化为 %r", config.kvcache_dtype, canonical)
        config.kvcache_dtype = canonical
    assert config.kvcache_dtype in CANONICAL_KVCACHE_DTYPES
    # "cuda" 的 FP16/BF16、INT8 与 FP8 KV 写入/decode 都经原生实现接进引擎；
    # INT8/FP8 的 prefix/chunked paged prefill 也直接读 payload、FP32 scale 页和 block table。
    # 量化 paged-prefill 仍为 correctness-first；INT8/FP8 decode 已接入原生 CUDA
    # warp 协作实现。backend 只按显式解析结果派发，不做运行时 fallback。
    if config.decode_qkv_preprocess_backend not in ("auto", "unfused", "cuda"):
        raise ValueError("decode_qkv_preprocess_backend 必须是 'auto'、'unfused' 或 'cuda'")
    if config.gdn_decode_frontend_backend not in ("auto", "unfused", "cuda"):
        raise ValueError("gdn_decode_frontend_backend 必须是 'auto'、'unfused' 或 'cuda'")
    if config.gdn_decode_core_backend not in ("auto", "fla", "cuda"):
        raise ValueError("gdn_decode_core_backend 必须是 'auto'、'fla' 或 'cuda'")
    if config.gdn_prefill_conv_backend not in ("torch", "fla"):
        raise ValueError("gdn_prefill_conv_backend 必须是 'torch' 或 'fla'")
    if config.quantization == "w8a8":
        logger.info("quantization %r 规范化为 %r", "w8a8", "w8a8_int8")
        config.quantization = "w8a8_int8"
    assert config.quantization in (None, "int8", "w8a8_int8", "w8a8_fp8")
    _resolve_operator_backend(config)
    assert config.attention_backend in ("flash_attn", "triton", "cuda")
    assert config.kv_eviction_recent_window >= 0
    if not 0.0 <= config.kv_eviction_low_watermark < config.kv_eviction_high_watermark <= 1.0:
        raise ValueError("KV eviction watermark 必须满足 0 <= low < high <= 1")
    if config.kv_eviction_preemption_window < 1:
        raise ValueError("KV eviction preemption window 必须 >= 1")
    if config.kv_eviction_preemption_threshold < 1:
        raise ValueError("KV eviction preemption threshold 必须 >= 1")
    if config.kv_eviction_min_retained_tokens is not None:
        # score 页与 payload 解耦：原精度及两种量化 KV 都按同一物理 slot/head
        # 生命周期统计 V/K 范数比，不能因 payload dtype 而改变驱逐语义。
        # speculative 路径保持 block-boundary draft 限长；rejected 槽的静态分数
        # 随后续物理重写幂等覆盖，开放尾块在封闭前不进入 eviction 候选。
        # 决策读 rank0 的分数分片，tp>1 的跨卡聚合未实现，显式拒绝
        assert config.tensor_parallel_size == 1, "KV 驱逐仅支持 tp=1"
        assert config.kv_eviction_min_retained_tokens >= config.kvcache_block_size, (
            "KV eviction retention floor 必须至少为一个 block size"
        )
        assert config.kv_eviction_min_retained_tokens % config.kvcache_block_size == 0, (
            "KV eviction retention floor 必须对齐 block size"
        )
    if config.prefix_cache_eviction_policy not in ("legacy", "lru", "arc"):
        raise ValueError(
            "prefix_cache_eviction_policy 必须是 'legacy'、'lru' 或 'arc'，"
            f"实际 {config.prefix_cache_eviction_policy!r}"
        )
    if config.preemption_recovery not in ("auto", "recompute", "hybrid_swap"):
        raise ValueError("preemption_recovery 必须是 'auto'、'recompute' 或 'hybrid_swap'")
    if config.hybrid_swap_max_checkpoints < 1:
        raise ValueError("hybrid_swap_max_checkpoints 必须 >= 1")
    if config.hybrid_swap_overflow not in ("recompute", "reject"):
        raise ValueError("hybrid_swap_overflow 必须是 'recompute' 或 'reject'")
    if config.hybrid_state_cache_slots < 1:
        raise ValueError("hybrid_state_cache_slots 必须 >= 1")
    if config.hybrid_state_cache_interval < config.kvcache_block_size:
        raise ValueError(
            f"hybrid_state_cache_interval 必须 >= kvcache_block_size={config.kvcache_block_size}，"
            f"实际 {config.hybrid_state_cache_interval}"
        )
    if config.enforce_eager is not None and type(config.enforce_eager) is not bool:
        raise TypeError("enforce_eager 必须是 bool 或 None（auto）")
    if config.hybrid_state_host_bytes is not None and (
        type(config.hybrid_state_host_bytes) is not int or config.hybrid_state_host_bytes < 0
    ):
        raise ValueError("hybrid_state_host_bytes 必须是非负整数（0 表示关闭 host 层）或 None（auto）")
    if type(config.hybrid_state_host_staging_slots) is not int or config.hybrid_state_host_staging_slots < 1:
        raise ValueError("hybrid_state_host_staging_slots 必须 >= 1")
    if type(config.hybrid_state_host_lookup) is not bool:
        raise TypeError("hybrid_state_host_lookup 必须是 bool")
    if type(config.hybrid_state_host_sync_restore) is not bool:
        raise TypeError("hybrid_state_host_sync_restore 必须是 bool")
    if config.hybrid_state_cache_interval % config.kvcache_block_size:
        raise ValueError(
            f"hybrid_state_cache_interval 必须是 kvcache_block_size={config.kvcache_block_size} "
            f"的整数倍，实际 {config.hybrid_state_cache_interval}"
        )
    if config.hybrid_swap_chunk_bytes < 1:
        raise ValueError("hybrid_swap_chunk_bytes 必须 >= 1")
    if config.hybrid_swap_host_bytes is not None:
        if type(config.hybrid_swap_host_bytes) is not int:
            raise TypeError("hybrid_swap_host_bytes 必须为正整数或 None")
        if config.hybrid_swap_host_bytes < 1:
            raise ValueError("hybrid_swap_host_bytes 必须为正整数或 None")
    assert config.speculative_method in ("ngram", "eagle3")
    assert config.num_speculative_tokens >= 1
    assert config.ngram_max >= config.ngram_min >= 1
    assert config.ngram_corpus_max_entries >= 1
    if type(config.w8a8_producer_fusion) is not bool:
        raise TypeError("w8a8_producer_fusion 必须是 bool")
    if config.w8a8_int8_producer_backend not in ("triton", "cuda"):
        raise ValueError("w8a8_int8_producer_backend 必须是 'triton' 或 'cuda'")
    if config.w8a8_int8_gemm_backend not in ("triton", "cuda", "cutlass"):
        raise ValueError("w8a8_int8_gemm_backend 必须是 'triton'、'cuda' 或 'cutlass'")
    if config.w8a8_fp8_producer_backend not in ("triton", "cuda"):
        raise ValueError("w8a8_fp8_producer_backend 必须是 'triton' 或 'cuda'")
    assert config.w8a8_fp8_gemm_backend in (
        "auto_probe",
        "scaled_mm",
        "triton_epilogue",
        "cutlass",
        "cuda",
    )
    # 正式 compressed-tensors 产物只能走严格 W8A8 loader；避免调用方漏传开关后
    # 按 FP 参数构造模型，直到 copy 时才因 dtype/显存峰值失败。
    #
    # 两层判路：这里只用顶层 format 字符串做一次廉价预判——它只描述
    # 存储契约，不是量化语义的事实源——决定要不要调用较重的
    # inspect_quant_artifact；量化语义（QuantScheme 匹配）的权威校验在
    # inspect_quant_artifact 内部完成，与显式传参冲突时两处都会报错。
    config_path = os.path.join(config.model, "config.json")
    try:
        with open(config_path, encoding="utf-8") as handle:
            raw_quant = json.load(handle).get("quantization_config")
    except (OSError, json.JSONDecodeError, AttributeError):
        raw_quant = None
    detected_plan = None
    if isinstance(raw_quant, dict) and raw_quant.get("quant_method") == "compressed-tensors":
        detected_plan = FORMAT_TO_EXECUTION_PLAN.get(raw_quant.get("format"))
    if detected_plan is not None:
        expected_quantization = detected_plan.value
        if config.quantization is None:
            config.quantization = expected_quantization
        elif config.quantization != expected_quantization:
            raise ValueError(
                f"compressed-tensors {raw_quant.get('format')!r} 产物必须使用 "
                f"quantization={expected_quantization!r}，当前传入 {config.quantization!r}"
            )
    if config.w8a8_fp8_gemm_backend != "auto_probe" and config.quantization != "w8a8_fp8":
        raise ValueError("w8a8_fp8_gemm_backend 显式指定后端只能与 quantization='w8a8_fp8' 同时使用")
    if config.w8a8_int8_producer_backend != "triton" and config.quantization != "w8a8_int8":
        raise ValueError("w8a8_int8_producer_backend='cuda' 只能与 quantization='w8a8_int8' 同时使用")
    if config.w8a8_int8_gemm_backend != "triton" and config.quantization != "w8a8_int8":
        raise ValueError("w8a8_int8_gemm_backend 显式指定后端只能与 quantization='w8a8_int8' 同时使用")
    if config.w8a8_fp8_producer_backend != "triton" and config.quantization != "w8a8_fp8":
        raise ValueError("w8a8_fp8_producer_backend='cuda' 只能与 quantization='w8a8_fp8' 同时使用")
    if config.quantization in ("w8a8_int8", "w8a8_fp8"):
        config.quant_artifact_metadata = artifact_inspector(
            config.model, tensor_parallel_size=config.tensor_parallel_size
        )
        # QuantScheme 匹配结果必须与 quantization 取值一致；两者不一致说明上面
        # 的廉价预判和 inspect 内部的权威校验对同一产物给出了不同答案，理论不可达。
        assert config.quant_artifact_metadata.execution_plan == config.quantization
    elif not config.w8a8_producer_fusion:
        raise ValueError("w8a8_producer_fusion 只能与 quantization='w8a8_int8'/'w8a8_fp8' 同时使用")
    loaded_hf_config = auto_config_loader(config.model)
    if getattr(loaded_hf_config, "model_type", None) == "qwen3_5":
        # 官方 4B checkpoint 是 multimodal wrapper；本阶段只实例化 language_model，
        # 下游统一消费扁平的 text config，避免各模块分别判断嵌套结构。
        config.hf_config = loaded_hf_config.text_config
        config.hf_config.architectures = ["Qwen3_5ForCausalLM"]
    else:
        config.hf_config = loaded_hf_config
    if type(config.enable_prefix_cache) is not bool:
        raise TypeError("enable_prefix_cache 必须是 bool")
    is_qwen35 = "Qwen3_5ForCausalLM" in (getattr(config.hf_config, "architectures", None) or [])
    # auto 字段在能力矩阵之前解析，让矩阵只校验已确定的取值；策略与各 backend 的
    # "auto" 相同：配置期按静态能力矩阵决定并记日志，之后不再回退。
    if config.enforce_eager is None:
        config.enforce_eager = False
        logger.info("enforce_eager=None 解析为 False（启用 CUDA graph）")
    if config.hybrid_state_host_bytes is None:
        host_error = _auto_hybrid_state_host_error(config)
        config.hybrid_state_host_bytes = 0 if host_error else HYBRID_STATE_HOST_BYTES_AUTO
        logger.info(
            "hybrid_state_host_bytes=None 解析为 %d%s",
            config.hybrid_state_host_bytes,
            f"（{host_error}）" if host_error else "",
        )
    if config.preemption_recovery == "auto":
        swap_error = _auto_hybrid_swap_error(config)
        config.preemption_recovery = "recompute" if swap_error else "hybrid_swap"
        logger.info(
            "preemption_recovery='auto' 解析为 %r%s",
            config.preemption_recovery,
            f"（{swap_error}）" if swap_error else "",
        )
    if config.preemption_recovery == "hybrid_swap" and config.hybrid_swap_host_bytes is None:
        config.hybrid_swap_host_bytes = HYBRID_SWAP_HOST_BYTES_AUTO
        logger.info("hybrid_swap_host_bytes=None 解析为 %d", config.hybrid_swap_host_bytes)
    if is_qwen35:
        unsupported = []
        if config.tensor_parallel_size != 1:
            unsupported.append("tensor_parallel_size 必须为 1")
        if config.kvcache_dtype == "fp16":
            if config.attention_backend != "flash_attn":
                unsupported.append("原精度 KV 要求 attention_backend='flash_attn'")
            if config.kvcache_block_size % 256 != 0:
                unsupported.append("flash-attn paged decode 要求 kvcache_block_size 是 256 的倍数")
        elif config.kvcache_dtype == "fp8_per_token_head":
            # 两个量化 KV 消费端都覆盖 head_dim=256：CUDA 是性能预设的默认路径；原生
            # CuTe prefill 与融合 decode 各自按 256 档实例化，由 kernel 入口显式校验。
            if config.attention_backend not in ("triton", "cuda"):
                unsupported.append("FP8 KV 要求 attention_backend='triton' 或 'cuda'")
        else:
            unsupported.append("kvcache_dtype 仅支持 'fp16' 或 'fp8_e4m3fn'")
        if config.quantization not in (None, "w8a8_int8", "w8a8_fp8"):
            unsupported.append("权重量化仅支持 compressed-tensors W8A8 INT8/FP8")
        if config.kv_eviction_min_retained_tokens is not None:
            unsupported.append("暂不支持 KV eviction")
        if config.speculative:
            unsupported.append("暂不支持 speculative decoding")
        # host 检查点层是 prefix 复用的扩展；与 hybrid_swap 的请求快照正交，两者可共存。
        # 两者与 CUDA graph 也可共存：异步传输必须排在 capture 之外（offload/swap 入口
        # 断言），restore 的消费者经 compute-stream event dependency 保证可见性。
        if config.hybrid_state_host_bytes and not config.enable_prefix_cache:
            unsupported.append("hybrid_state_host_bytes 要求 enable_prefix_cache=True")
        if unsupported:
            raise ValueError("Qwen3.5 text-only 配置不受支持：" + "；".join(unsupported))
    elif config.preemption_recovery == "hybrid_swap":
        raise ValueError("hybrid_swap 仅支持 Qwen3.5 text-only")
    elif config.hybrid_state_host_bytes:
        raise ValueError("hybrid_state_host_bytes 仅支持 Qwen3.5 text-only")
    gdn_frontend_error = _cuda_gdn_decode_frontend_error(config)
    if config.gdn_decode_frontend_backend == "auto":
        # 与 decode_qkv_preprocess_backend 同一策略：配置期按静态能力矩阵解析并记日志，
        # 不在 ModelRunner 或 kernel 错误后回退；GPU 架构仍由 ModelRunner 显式拒绝。
        config.gdn_decode_frontend_backend = "unfused" if gdn_frontend_error else "cuda"
        logger.info(
            "gdn_decode_frontend_backend='auto' 解析为 %r%s",
            config.gdn_decode_frontend_backend,
            f"（{gdn_frontend_error}）" if gdn_frontend_error else "",
        )
    elif config.gdn_decode_frontend_backend == "cuda" and gdn_frontend_error:
        raise ValueError(gdn_frontend_error)
    core_error = _cuda_gdn_decode_core_error(config)
    if config.gdn_decode_core_backend == "auto":
        # 与 frontend 同一策略：配置期按静态能力矩阵解析并记日志（T3/T5/T6 门禁于 2026-09-15 全过后
        # 切为默认 cuda，spec §2.3）；frontend 已解析为 unfused 时 core_error 非空，落到 fla。
        config.gdn_decode_core_backend = "fla" if core_error else "cuda"
        logger.info(
            "gdn_decode_core_backend='auto' 解析为 %r%s",
            config.gdn_decode_core_backend,
            f"（{core_error}）" if core_error else "",
        )
    elif config.gdn_decode_core_backend == "cuda" and core_error:
        raise ValueError(core_error)
    cuda_preprocess_error = _cuda_decode_qkv_preprocess_error(config)
    if config.decode_qkv_preprocess_backend == "auto":
        # auto 是配置期、可审计的默认策略：只按静态能力矩阵选择，不在 ModelRunner
        # 或 kernel 错误后回退。GPU 架构仍由 ModelRunner 显式拒绝。
        config.decode_qkv_preprocess_backend = "unfused" if cuda_preprocess_error else "cuda"
        logger.info(
            "decode_qkv_preprocess_backend='auto' 解析为 %r%s",
            config.decode_qkv_preprocess_backend,
            f"（{cuda_preprocess_error}）" if cuda_preprocess_error else "",
        )
    elif config.decode_qkv_preprocess_backend == "cuda" and cuda_preprocess_error:
        raise ValueError(cuda_preprocess_error)
    config.max_model_len = min(
        config.max_model_len, config.hf_config.max_position_embeddings
    )  # 训练时确定的最大绝对上下文长度，由位置编码确认
    if config.speculative_method == "eagle3":
        # 只做"配置是否自洽"检查，不加载权重（真正加载在
        # myvllm/models/eagle3.py 的加载函数里，两处重复校验服务不同调用路径：
        # 这里更早失败，避免 Scheduler/ModelRunner 构造到一半才报错）。
        assert config.eagle3_model is not None and os.path.isdir(config.eagle3_model), (
            "speculative_method='eagle3' 需要提供存在的 eagle3_model 目录"
        )
        # draft KV 是每序列的普通张量，不接入 BlockManager 也不做跨卡切分；
        # Stage B 设计明确不做 TP（Global Constraints），跨卡组合未实现。
        assert config.tensor_parallel_size == 1, "speculative_method='eagle3' 不支持 tensor_parallel_size>1"
        eagle_config_path = os.path.join(config.eagle3_model, "config.json")
        with open(eagle_config_path, encoding="utf-8") as handle:
            eagle_hf_config = json.load(handle)
        for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"):
            target_value = getattr(config.hf_config, key)
            eagle_value = eagle_hf_config.get(key)
            assert eagle_value == target_value, (
                f"EAGLE-3 checkpoint {key}={eagle_value!r} 与目标模型 {key}={target_value!r} 不一致"
            )
        if config.eagle3_draft_kv_max_tokens is None:
            config.eagle3_draft_kv_max_tokens = config.max_model_len
        assert config.eagle3_draft_kv_max_tokens >= 1
    # 多进程 worker 与广播 RPC 已移除：tp>1 没有执行路径，必须在配置期显式拒绝。
    # 放在各特性自己的 tp 检查之后，让更具体的拒绝原因先报出来；字段保留是为了
    # benchmark 的 resolved_config 格式不变。
    assert config.tensor_parallel_size == 1, "仅支持 tensor_parallel_size=1（tp=1）：多进程 worker 已移除"
