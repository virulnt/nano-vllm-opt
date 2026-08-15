"""引擎启动前的配置解析与准入检查。"""

import importlib.util
import json
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from myvllm.engine.kv.backend import FLASH_ATTN_PAGE_SIZE
from myvllm.engine.kv.quant import (
    KVQuantMode,
    get_kv_quant_mode,
    normalize_kvcache_dtype,
)
from myvllm.quant.mtp_draft_vocab import load_draft_vocab
from myvllm.quant.scheme import FORMAT_TO_EXECUTION_PLAN
from operators.recurrent.gdn.checkpoint_contracts import CHECKPOINT_DTYPES, QUANTIZED_CHECKPOINT_DTYPES

if TYPE_CHECKING:
    from myvllm.config import Config

logger = logging.getLogger("myvllm.config")

HYBRID_STATE_HOST_BYTES_AUTO = 2 * 2**30
HYBRID_SWAP_HOST_BYTES_AUTO = 2 * 2**30


def _cuda_gdn_decode_frontend_error(config: "Config") -> str | None:
    """返回 CUDA GDN frontend 不支持当前配置的原因。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "CUDA GDN decode frontend 只支持 Qwen3.5 text-only"

    geometry = (
        getattr(config.hf_config, "linear_num_key_heads", None),
        getattr(config.hf_config, "linear_num_value_heads", None),
        getattr(config.hf_config, "linear_key_head_dim", None),
        getattr(config.hf_config, "linear_value_head_dim", None),
        getattr(config.hf_config, "linear_conv_kernel_dim", None),
    )
    if geometry not in {(16, 32, 128, 128, 4), (16, 48, 128, 128, 4)}:
        return f"CUDA GDN decode frontend v1 要求 16/32 或 16/48 heads、128/128/4，当前 {geometry}"
    if getattr(config.hf_config, "dtype", None) is not torch.bfloat16:
        return f"CUDA GDN decode frontend v1 只支持 BF16，当前 {getattr(config.hf_config, 'dtype', None)}"
    return None


def _cuda_gdn_decode_core_error(config: "Config") -> str | None:
    """返回 CUDA GDN core 不支持当前配置的原因。"""
    error = _cuda_gdn_decode_frontend_error(config)
    if error:
        return error.replace(
            "CUDA GDN decode frontend",
            "CUDA GDN decode core",
            1,
        )
    if config.gdn_decode_frontend_backend != "cuda":
        return "gdn_decode_core_backend='cuda' 要求 gdn_decode_frontend_backend='cuda'"
    return None


def _check_qwen35_gdn_backends(config: "Config") -> None:
    """校验 Qwen3.5 GDN 的预填充 / 解码后端；两者都没有回退实现，不支持的组合直接报错。"""
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (12, 0)}:
        raise ValueError(f"Qwen3.5 GDN（FlashInfer 预填充 + CUDA 解码）只支持 sm_89 / sm_120，当前 sm_{capability[0]}{capability[1]}")
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as flashinfer_chunk
    except ImportError as exc:
        raise ValueError("Qwen3.5 GDN 预填充需要可导入的 FlashInfer（flashinfer-python）") from exc
    if not callable(flashinfer_chunk):
        raise TypeError("FlashInfer 缺少可调用的 chunk_gated_delta_rule 接口")

    if config.gdn_prefill_conv_backend == "cuda":
        # native kernel 只实现 BF16 激活 / 权重与 W=4；其余组合在这里拒绝，避免进到 kernel 才报契约错误；
        # 必须放在 hf_config 加载之后。
        conv_kernel = getattr(config.hf_config, "linear_conv_kernel_dim", None)
        if getattr(config.hf_config, "dtype", None) is not torch.bfloat16 or conv_kernel != 4:
            raise ValueError(
                "gdn_prefill_conv_backend='cuda' 要求 BF16 且 linear_conv_kernel_dim=4，"
                f"当前 {getattr(config.hf_config, 'dtype', None)} / {conv_kernel}"
            )

    frontend_error = _cuda_gdn_decode_frontend_error(config)
    if config.gdn_decode_frontend_backend == "auto":
        if frontend_error:
            raise ValueError(f"gdn_decode_frontend_backend='auto' 无可用后端：{frontend_error}")
        config.gdn_decode_frontend_backend = "cuda"
    elif config.gdn_decode_frontend_backend == "cuda" and frontend_error:
        raise ValueError(frontend_error)

    # decode core 只剩 CUDA 实现；它要求 frontend=cuda，所以显式 unfused frontend 也在这里被拒绝。
    core_error = _cuda_gdn_decode_core_error(config)
    if core_error:
        raise ValueError(core_error)
    config.gdn_decode_core_backend = "cuda"


def _cuda_decode_qkv_preprocess_error(config: "Config") -> str | None:
    """返回 CUDA decode QKV preprocess 不支持当前配置的原因。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3ForCausalLM" not in architectures:
        return "CUDA decode QK preprocess 只支持 Qwen3ForCausalLM"

    mode = get_kv_quant_mode(config.kvcache_dtype)
    if mode not in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        return "CUDA decode QK preprocess 只支持 INT8/FP8 per-token-head KV"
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


_OPERATOR_BACKEND_ALIASES = {"cuda": "cutlass"}

_OPERATOR_BACKEND_DEFAULTS = {
    "triton": {
        "attention_backend": "triton",
        "w8a8_int8_producer_backend": "triton",
        "w8a8_fp8_producer_backend": "triton",
        "w8a8_int8_gemm_backend": "triton",
        "w8a8_fp8_gemm_backend": "triton_epilogue",
    },
    "cutlass": {
        "attention_backend": "cuda",
        "w8a8_int8_producer_backend": "cuda",
        "w8a8_fp8_producer_backend": "cuda",
        "w8a8_int8_gemm_backend": "cutlass",
        "w8a8_fp8_gemm_backend": "cutlass",
    },
}

_QUANT_SCOPED_BACKEND_FIELDS = {
    "w8a8_int8_producer_backend": "w8a8_int8",
    "w8a8_int8_gemm_backend": "w8a8_int8",
    "w8a8_fp8_producer_backend": "w8a8_fp8",
    "w8a8_fp8_gemm_backend": "w8a8_fp8",
}


def _auto_gdn_checkpoint_error(config: "Config", feature: str) -> str | None:
    """CPU 层与 8-bit 检查点格式的 auto 解析共用同一组前提：Qwen3.5 且开启前缀缓存。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return f"{feature}只支持 Qwen3.5 text-only"
    if not config.enable_prefix_cache:
        return f"{feature}要求 enable_prefix_cache=True"
    return None


def _auto_hybrid_swap_error(config: "Config") -> str | None:
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "hybrid_swap 仅支持 Qwen3.5 text-only"
    return None


def _flash_prefill_error(config: "Config") -> str | None:
    """返回量化 KV 的 prefill 不能走 flash-attn 的原因；可用时返回 None。"""
    if get_kv_quant_mode(config.kvcache_dtype) not in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        return "quantized_prefill_backend='flash_attn' 要求量化 KV（int8 / fp8_per_token_head）"
    if config.attention_backend != "cuda":
        return "quantized_prefill_backend='flash_attn' 要求 attention_backend='cuda'（KV 写入与 decode 仍走 CUDA）"
    # 反量化页按 flash-attn 的 256-token 分页重排，要求 cache block 能整拼或整分 256。
    block = config.kvcache_block_size
    if FLASH_ATTN_PAGE_SIZE % block and block % FLASH_ATTN_PAGE_SIZE:
        return (
            f"quantized_prefill_backend='flash_attn' 要求 kvcache_block_size 整除 {FLASH_ATTN_PAGE_SIZE} "
            f"或是它的倍数，实际 {block}"
        )
    if importlib.util.find_spec("flash_attn") is None:
        return "quantized_prefill_backend='flash_attn' 需要安装 flash-attn"
    return None


def _validate_quantized_prefill_backend(config: "Config") -> None:
    """解析 / 校验量化 KV 的 prefill 消费端；显式 flash_attn 不满足前提时报错，不回退到 native。"""
    backend = config.quantized_prefill_backend
    if backend not in ("auto", "native", "flash_attn"):
        raise ValueError(f"quantized_prefill_backend 必须是 'auto'、'native' 或 'flash_attn'，实际 {backend!r}")
    if backend == "native":
        return
    error = _flash_prefill_error(config)
    if backend == "auto":
        config.quantized_prefill_backend = "native" if error else "flash_attn"
        logger.info(
            "quantized_prefill_backend='auto' 解析为 %r%s",
            config.quantized_prefill_backend,
            f"（{error}）" if error else "",
        )
        return
    if error:
        raise (ImportError if "需要安装" in error else ValueError)(error)


def _resolve_operator_backend(config: "Config") -> None:
    """解析 operator preset；显式子配置优先。"""
    requested = config.operator_backend
    config.operator_backend = _OPERATOR_BACKEND_ALIASES.get(requested, requested)

    if config.operator_backend not in _OPERATOR_BACKEND_DEFAULTS:
        raise ValueError(f"operator_backend 必须是 'triton'、'cutlass' 或输入别名 'cuda'，实际 {requested!r}")

    defaults = _OPERATOR_BACKEND_DEFAULTS[config.operator_backend]
    triton_defaults = _OPERATOR_BACKEND_DEFAULTS["triton"]
    resolved = {}

    for name, value in defaults.items():
        if getattr(config, name) is not None:
            continue

        required = _QUANT_SCOPED_BACKEND_FIELDS.get(name)
        if required is not None and config.quantization != required:
            setattr(config, name, triton_defaults[name])
            continue

        setattr(config, name, value)
        resolved[name] = value

    if config.operator_backend != "triton":
        logger.info(
            "operator_backend=%r%s 解析为 %s（未列字段为显式值或不适用于 quantization=%r）",
            config.operator_backend,
            f"（由 {requested!r} 规范化）" if requested != config.operator_backend else "",
            resolved,
            config.quantization,
        )


def _check_speculative(config: "Config", is_qwen35: bool) -> None:
    """校验 MTP 投机配置，并把 MTP 注意力层计入 KV 布局（``hf_config.mtp_kv_layers``）。

    MTP 层与主模型共用 block table，但有自己的一层 K/V；KV 字节数、swap 页几何都经
    ``kv/layout.py`` 的 ``_kv_dims`` 读取这个层数，因此必须在 swap 几何推导之前写入。
    """
    config.hf_config.mtp_kv_layers = 0
    if config.speculative_method is None:
        if config.mtp_draft_vocab is not None:
            raise ValueError("mtp_draft_vocab 只在 speculative_method='mtp' 时有效")
        return
    if config.speculative_method != "mtp":
        raise ValueError(f"speculative_method 只支持 None 或 'mtp'，实际 {config.speculative_method!r}")
    if type(config.num_speculative_tokens) is not int or config.num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens 必须是 >= 1 的整数")
    if not is_qwen35:
        raise ValueError("speculative_method='mtp' 只支持 Qwen3.5 text-only")
    if getattr(config.hf_config, "mtp_num_hidden_layers", 0) != 1:
        raise ValueError(
            f"speculative_method='mtp' 要求 mtp_num_hidden_layers=1，当前 {getattr(config.hf_config, 'mtp_num_hidden_layers', 0)}"
        )
    if config.mtp_model is None or not os.path.isfile(os.path.join(config.mtp_model, "mtp.safetensors")):
        raise ValueError("speculative_method='mtp' 需要 mtp_model 指向含 mtp.safetensors 的目录")
    if config.kvcache_dtype != "fp8_per_token_head":
        raise ValueError(
            f"speculative_method='mtp' 要求 kvcache_dtype='fp8_per_token_head'，当前 {config.kvcache_dtype!r}"
        )
    # 验证步把 decode 行当作 1+k 个 query 的变长批执行，GDN 走逐位置 CUDA kernel。
    # enforce_eager=False 时只捕获纯验证批的 graph（见 engine/spec_graph.py）。
    if config.gdn_decode_core_backend != "cuda":
        raise ValueError(
            f"speculative_method='mtp' 要求 gdn_decode_core_backend 解析为 'cuda'，当前 {config.gdn_decode_core_backend!r}"
        )
    if config.mtp_draft_vocab is not None:
        load_draft_vocab(config.mtp_draft_vocab, config.hf_config.vocab_size)
    config.hf_config.mtp_kv_layers = 1


def run_preflight(
    config: "Config",
    *,
    auto_config_loader: Callable[[str], Any],
    artifact_inspector: Callable[..., Any],
) -> None:
    """规范化 Config，并拒绝不支持的执行组合。

    用户可见的校验一律显式抛错而非 ``assert``：``python -O`` 会剥掉断言，非法配置会被静默放行。
    """
    if not os.path.isdir(config.model):
        raise ValueError(f"model 目录不存在：{config.model!r}")
    if config.tensor_parallel_size != 1:
        raise ValueError("仅支持 tensor_parallel_size=1（tp=1）")
    block_size = config.kvcache_block_size
    if block_size < 16 or block_size & (block_size - 1):
        raise ValueError(f"kvcache_block_size 必须是不小于 16 的 2 的幂，实际 {block_size}")

    canonical = normalize_kvcache_dtype(config.kvcache_dtype)
    if canonical != config.kvcache_dtype:
        logger.info(
            "kvcache_dtype %r 规范化为 %r",
            config.kvcache_dtype,
            canonical,
        )
        config.kvcache_dtype = canonical

    if config.decode_qkv_preprocess_backend not in ("auto", "unfused", "cuda"):
        raise ValueError("decode_qkv_preprocess_backend 必须是 'auto'、'unfused' 或 'cuda'")
    if config.gdn_decode_frontend_backend not in ("auto", "unfused", "cuda"):
        raise ValueError("gdn_decode_frontend_backend 必须是 'auto'、'unfused' 或 'cuda'")
    if config.gdn_decode_core_backend not in ("auto", "cuda"):
        raise ValueError("gdn_decode_core_backend 必须是 'auto' 或 'cuda'")
    if config.gdn_prefill_conv_backend not in ("torch", "cuda"):
        raise ValueError("gdn_prefill_conv_backend 必须是 'torch' 或 'cuda'")
    if config.gdn_prefill_core_backend != "flashinfer":
        raise ValueError("gdn_prefill_core_backend 必须是 'flashinfer'")

    if config.quantization == "w8a8":
        logger.info("quantization 'w8a8' 规范化为 'w8a8_int8'")
        config.quantization = "w8a8_int8"
    if config.quantization not in (None, "w8a8_int8", "w8a8_fp8"):
        raise ValueError(
            f"quantization 必须是 None、'w8a8_int8' 或 'w8a8_fp8'（compressed-tensors 产物），实际 {config.quantization!r}"
        )

    # 先从 artifact 顶层格式推导量化执行方案，再解析 operator preset：preset 里 W8A8 相关字段
    # 只对匹配的 quantization 生效，放在推导之前会让未显式传 quantization 的 FP8/INT8 产物
    # 全部落到 Triton 默认值。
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
        expected = detected_plan.value
        if config.quantization is None:
            config.quantization = expected
        elif config.quantization != expected:
            raise ValueError(
                f"compressed-tensors {raw_quant.get('format')!r} "
                f"必须使用 quantization={expected!r}，"
                f"当前 {config.quantization!r}"
            )

    _resolve_operator_backend(config)

    if config.attention_backend not in ("flash_attn", "triton", "cuda"):
        raise ValueError(f"attention_backend 必须是 'flash_attn'、'triton' 或 'cuda'，实际 {config.attention_backend!r}")
    _validate_quantized_prefill_backend(config)
    if config.kv_eviction_recent_window < 0:
        raise ValueError("kv_eviction_recent_window 必须 >= 0")

    if not (0.0 <= config.kv_eviction_low_watermark < config.kv_eviction_high_watermark <= 1.0):
        raise ValueError("KV eviction watermark 必须满足 0 <= low < high <= 1")
    if config.kv_eviction_preemption_window < 1:
        raise ValueError("KV eviction preemption window 必须 >= 1")
    if config.kv_eviction_preemption_threshold < 1:
        raise ValueError("KV eviction preemption threshold 必须 >= 1")

    if config.kv_eviction_min_retained_tokens is not None:
        if config.kv_eviction_min_retained_tokens < config.kvcache_block_size:
            raise ValueError("KV eviction retention floor 必须至少为一个 block size")
        if config.kv_eviction_min_retained_tokens % config.kvcache_block_size:
            raise ValueError("KV eviction retention floor 必须对齐 block size")

    if config.prefix_cache_eviction_policy not in ("legacy", "lru", "arc"):
        raise ValueError("prefix_cache_eviction_policy 必须是 'legacy'、'lru' 或 'arc'")

    if config.preemption_recovery not in (
        "auto",
        "recompute",
        "hybrid_swap",
    ):
        raise ValueError("preemption_recovery 必须是 'auto'、'recompute' 或 'hybrid_swap'")
    if config.hybrid_swap_max_checkpoints is not None and (
        type(config.hybrid_swap_max_checkpoints) is not int or config.hybrid_swap_max_checkpoints < 1
    ):
        raise ValueError("hybrid_swap_max_checkpoints 必须为 >= 1 的整数或 None")
    if type(config.preemption_watermark) is not bool:
        raise TypeError("preemption_watermark 必须是 bool")
    restore_tokens = config.hybrid_swap_restore_headroom_tokens
    if restore_tokens is not None:
        if type(restore_tokens) is not int:
            raise TypeError("hybrid_swap_restore_headroom_tokens 必须是整数或 None")
        if not 0 <= restore_tokens <= block_size:
            raise ValueError(f"hybrid_swap_restore_headroom_tokens 必须在 0..{block_size} 内或为 None")
    if config.hybrid_swap_overflow not in ("recompute", "reject"):
        raise ValueError("hybrid_swap_overflow 必须是 'recompute' 或 'reject'")
    if config.hybrid_state_cache_slots < 1:
        raise ValueError("hybrid_state_cache_slots 必须 >= 1")
    if config.hybrid_state_gpu_eviction_policy not in ("lru", "arc"):
        raise ValueError("hybrid_state_gpu_eviction_policy 必须是 'lru' 或 'arc'")
    if config.hybrid_state_cache_interval < config.kvcache_block_size:
        raise ValueError(f"hybrid_state_cache_interval 必须 >= kvcache_block_size={config.kvcache_block_size}")
    if config.hybrid_state_cache_interval % config.kvcache_block_size:
        raise ValueError(f"hybrid_state_cache_interval 必须是 kvcache_block_size={config.kvcache_block_size} 的整数倍")

    if config.enforce_eager is not None and type(config.enforce_eager) is not bool:
        raise TypeError("enforce_eager 必须是 bool 或 None")

    if config.hybrid_state_host_bytes is not None and (
        type(config.hybrid_state_host_bytes) is not int or config.hybrid_state_host_bytes < 0
    ):
        raise ValueError("hybrid_state_host_bytes 必须是非负整数或 None")
    if type(config.hybrid_state_host_staging_slots) is not int or config.hybrid_state_host_staging_slots < 1:
        raise ValueError("hybrid_state_host_staging_slots 必须 >= 1")
    if type(config.hybrid_state_host_lookup) is not bool:
        raise TypeError("hybrid_state_host_lookup 必须是 bool")
    if type(config.hybrid_state_host_sync_restore) is not bool:
        raise TypeError("hybrid_state_host_sync_restore 必须是 bool")
    if config.hybrid_state_materialization not in (None, "step_end", "in_kernel"):
        raise ValueError("hybrid_state_materialization 必须是 'step_end'、'in_kernel' 或 None")
    if config.hybrid_state_checkpoint_dtype is not None and config.hybrid_state_checkpoint_dtype not in CHECKPOINT_DTYPES:
        raise ValueError(f"hybrid_state_checkpoint_dtype 必须是 {CHECKPOINT_DTYPES} 之一或 None")
    if config.hybrid_state_active_dtype is not None and config.hybrid_state_active_dtype not in CHECKPOINT_DTYPES:
        raise ValueError(f"hybrid_state_active_dtype 必须是 {CHECKPOINT_DTYPES} 之一或 None")

    if config.hybrid_swap_chunk_bytes < 1:
        raise ValueError("hybrid_swap_chunk_bytes 必须 >= 1")
    if config.hybrid_swap_host_bytes is not None:
        if type(config.hybrid_swap_host_bytes) is not int:
            raise TypeError("hybrid_swap_host_bytes 必须为正整数或 None")
        if config.hybrid_swap_host_bytes < 1:
            raise ValueError("hybrid_swap_host_bytes 必须为正整数或 None")

    if type(config.w8a8_producer_fusion) is not bool:
        raise TypeError("w8a8_producer_fusion 必须是 bool")
    if config.w8a8_int8_producer_backend not in ("triton", "cuda"):
        raise ValueError("w8a8_int8_producer_backend 必须是 'triton' 或 'cuda'")
    if config.w8a8_int8_gemm_backend not in (
        "triton",
        "cuda",
        "cutlass",
    ):
        raise ValueError("w8a8_int8_gemm_backend 必须是 'triton'、'cuda' 或 'cutlass'")
    if config.w8a8_fp8_producer_backend not in ("triton", "cuda"):
        raise ValueError("w8a8_fp8_producer_backend 必须是 'triton' 或 'cuda'")
    if config.w8a8_fp8_gemm_backend not in ("scaled_mm", "triton_epilogue", "cutlass", "cuda"):
        raise ValueError("w8a8_fp8_gemm_backend 必须是 'scaled_mm'、'triton_epilogue'、'cutlass' 或 'cuda'")

    if config.w8a8_fp8_gemm_backend != "triton_epilogue" and config.quantization != "w8a8_fp8":
        raise ValueError("w8a8_fp8_gemm_backend 显式后端只能与 quantization='w8a8_fp8' 一起使用")
    if config.w8a8_int8_producer_backend != "triton" and config.quantization != "w8a8_int8":
        raise ValueError("w8a8_int8_producer_backend='cuda' 只能与 quantization='w8a8_int8' 一起使用")
    if config.w8a8_int8_gemm_backend != "triton" and config.quantization != "w8a8_int8":
        raise ValueError("w8a8_int8_gemm_backend 显式后端只能与 quantization='w8a8_int8' 一起使用")
    if config.w8a8_fp8_producer_backend != "triton" and config.quantization != "w8a8_fp8":
        raise ValueError("w8a8_fp8_producer_backend='cuda' 只能与 quantization='w8a8_fp8' 一起使用")

    if config.quantization in ("w8a8_int8", "w8a8_fp8"):
        config.quant_artifact_metadata = artifact_inspector(config.model)
        if config.quant_artifact_metadata.execution_plan != config.quantization:
            raise RuntimeError(
                f"artifact 执行方案 {config.quant_artifact_metadata.execution_plan!r} "
                f"与 quantization={config.quantization!r} 不一致"
            )
    elif not config.w8a8_producer_fusion:
        raise ValueError("w8a8_producer_fusion 只能用于 W8A8 quantization")

    loaded_hf_config = auto_config_loader(config.model)
    if getattr(loaded_hf_config, "model_type", None) == "qwen3_5":
        config.hf_config = loaded_hf_config.text_config
        config.hf_config.architectures = ["Qwen3_5ForCausalLM"]
    else:
        config.hf_config = loaded_hf_config

    if type(config.enable_prefix_cache) is not bool:
        raise TypeError("enable_prefix_cache 必须是 bool")

    is_qwen35 = "Qwen3_5ForCausalLM" in (getattr(config.hf_config, "architectures", None) or [])

    # 先解析 auto，再执行能力矩阵校验。
    if config.enforce_eager is None:
        config.enforce_eager = False
        logger.info("enforce_eager=None 解析为 False")

    if config.hybrid_state_host_bytes is None:
        error = _auto_gdn_checkpoint_error(config, "GDN checkpoint CPU 层")
        config.hybrid_state_host_bytes = 0 if error else HYBRID_STATE_HOST_BYTES_AUTO
        logger.info(
            "hybrid_state_host_bytes=None 解析为 %d%s",
            config.hybrid_state_host_bytes,
            f"（{error}）" if error else "",
        )

    if config.hybrid_state_materialization is None:
        error = _auto_gdn_checkpoint_error(config, "GDN checkpoint in_kernel 导出")
        if error is None and config.max_num_batched_tokens < 64:
            error = "GDN checkpoint in_kernel 导出要求 max_num_batched_tokens >= 64"
        config.hybrid_state_materialization = "step_end" if error else "in_kernel"
        logger.info(
            "hybrid_state_materialization=None 解析为 %r%s",
            config.hybrid_state_materialization,
            f"（{error}）" if error else "",
        )

    # auto 的 8-bit 格式默认 FP8（与 FP8 权重 / 激活 / KV 主线一致）；另一侧已显式选了 8-bit 格式时跟随它，
    # 活动态与检查点之间没有 INT8 ↔ FP8 的直接转换。
    state_quant_default = next(
        (
            dtype
            for dtype in (config.hybrid_state_active_dtype, config.hybrid_state_checkpoint_dtype)
            if dtype in QUANTIZED_CHECKPOINT_DTYPES
        ),
        "fp8",
    )
    if config.hybrid_state_checkpoint_dtype is None:
        error = _auto_gdn_checkpoint_error(config, f"GDN checkpoint {state_quant_default.upper()} 格式")
        config.hybrid_state_checkpoint_dtype = "fp32" if error else state_quant_default
        logger.info(
            "hybrid_state_checkpoint_dtype=None 解析为 %r%s",
            config.hybrid_state_checkpoint_dtype,
            f"（{error}）" if error else "",
        )

    if config.hybrid_state_active_dtype is None:
        config.hybrid_state_active_dtype = state_quant_default if is_qwen35 else "fp32"
        logger.info("hybrid_state_active_dtype=None 解析为 %r", config.hybrid_state_active_dtype)

    if config.preemption_recovery == "auto":
        error = _auto_hybrid_swap_error(config)
        config.preemption_recovery = "recompute" if error else "hybrid_swap"
        logger.info(
            "preemption_recovery='auto' 解析为 %r%s",
            config.preemption_recovery,
            f"（{error}）" if error else "",
        )

    if restore_tokens is not None and (
        config.preemption_recovery != "hybrid_swap" or not config.preemption_watermark
    ):
        raise ValueError("hybrid_swap_restore_headroom_tokens 仅支持 hybrid_swap 且 preemption_watermark=True")
    if config.preemption_recovery == "hybrid_swap" and config.preemption_watermark and restore_tokens is None:
        config.hybrid_swap_restore_headroom_tokens = block_size
        logger.info("hybrid_swap_restore_headroom_tokens=None 解析为 %d", block_size)

    if config.preemption_recovery == "hybrid_swap" and config.hybrid_swap_host_bytes is None:
        config.hybrid_swap_host_bytes = HYBRID_SWAP_HOST_BYTES_AUTO
        logger.info(
            "hybrid_swap_host_bytes=None 解析为 %d",
            config.hybrid_swap_host_bytes,
        )

    if is_qwen35:
        unsupported = []

        if config.kvcache_dtype == "fp16":
            if config.attention_backend != "flash_attn":
                unsupported.append("原精度 KV 要求 attention_backend='flash_attn'")
            if config.kvcache_block_size % 256 != 0:
                unsupported.append("flash-attn paged decode 要求 kvcache_block_size 是 256 的倍数")
        elif config.kvcache_dtype == "fp8_per_token_head":
            if config.attention_backend not in ("triton", "cuda"):
                unsupported.append("FP8 KV 要求 attention_backend='triton' 或 'cuda'")
        else:
            unsupported.append("kvcache_dtype 仅支持 'fp16' 或 'fp8_per_token_head'")

        if config.quantization not in (
            None,
            "w8a8_int8",
            "w8a8_fp8",
        ):
            unsupported.append("权重量化仅支持 compressed-tensors W8A8 INT8/FP8")
        if config.kv_eviction_min_retained_tokens is not None:
            unsupported.append("暂不支持 KV eviction")
        if config.hybrid_state_host_bytes and not config.enable_prefix_cache:
            unsupported.append("hybrid_state_host_bytes 要求 enable_prefix_cache=True")
        if config.hybrid_state_materialization == "in_kernel":
            if not config.enable_prefix_cache:
                unsupported.append("hybrid_state_materialization='in_kernel' 要求 enable_prefix_cache=True")
            # 导出点落在 64-token 分块的块起点上；预算装不下一个分块时一步内不存在内部点。
            if config.max_num_batched_tokens < 64:
                unsupported.append("hybrid_state_materialization='in_kernel' 要求 max_num_batched_tokens >= 64")
        if config.hybrid_state_checkpoint_dtype != "fp32":
            if not config.enable_prefix_cache:
                unsupported.append(
                    f"hybrid_state_checkpoint_dtype={config.hybrid_state_checkpoint_dtype!r} 要求 enable_prefix_cache=True"
                )
        if (
            config.hybrid_state_active_dtype in QUANTIZED_CHECKPOINT_DTYPES
            and config.hybrid_state_checkpoint_dtype in QUANTIZED_CHECKPOINT_DTYPES
            and config.hybrid_state_active_dtype != config.hybrid_state_checkpoint_dtype
        ):
            unsupported.append(
                f"hybrid_state_active_dtype={config.hybrid_state_active_dtype!r} 与 "
                f"hybrid_state_checkpoint_dtype={config.hybrid_state_checkpoint_dtype!r} 不能混用两种 8-bit 格式"
            )

        if unsupported:
            raise ValueError("Qwen3.5 text-only 配置不受支持：" + "；".join(unsupported))

    elif config.preemption_recovery == "hybrid_swap":
        raise ValueError("hybrid_swap 仅支持 Qwen3.5 text-only")
    elif config.hybrid_state_host_bytes:
        raise ValueError("hybrid_state_host_bytes 仅支持 Qwen3.5 text-only")
    elif config.hybrid_state_materialization != "step_end":
        raise ValueError("hybrid_state_materialization='in_kernel' 仅支持 Qwen3.5 text-only")
    elif config.hybrid_state_checkpoint_dtype != "fp32":
        raise ValueError(
            f"hybrid_state_checkpoint_dtype={config.hybrid_state_checkpoint_dtype!r} 仅支持 Qwen3.5 text-only"
        )
    elif config.hybrid_state_active_dtype != "fp32":
        raise ValueError(f"hybrid_state_active_dtype={config.hybrid_state_active_dtype!r} 仅支持 Qwen3.5 text-only")

    if is_qwen35:
        _check_qwen35_gdn_backends(config)
    elif config.gdn_decode_frontend_backend == "cuda" or config.gdn_decode_core_backend == "cuda":
        raise ValueError(_cuda_gdn_decode_core_error(config) or "CUDA GDN decode 只支持 Qwen3.5 text-only")
    else:
        # 非 GDN 模型不读这两个字段；frontend 沿用原解析值，core 保持 auto 只作 graph key 的一部分。
        config.gdn_decode_frontend_backend = "unfused"

    preprocess_error = _cuda_decode_qkv_preprocess_error(config)
    if config.decode_qkv_preprocess_backend == "auto":
        config.decode_qkv_preprocess_backend = "unfused" if preprocess_error else "cuda"
        logger.info(
            "decode_qkv_preprocess_backend='auto' 解析为 %r%s",
            config.decode_qkv_preprocess_backend,
            f"（{preprocess_error}）" if preprocess_error else "",
        )
    elif config.decode_qkv_preprocess_backend == "cuda" and preprocess_error:
        raise ValueError(preprocess_error)

    config.max_model_len = min(
        config.max_model_len,
        config.hf_config.max_position_embeddings,
    )

    _check_speculative(config, is_qwen35)

    if config.preemption_recovery == "hybrid_swap" and config.hybrid_swap_max_checkpoints is None:
        # 放在 max_model_len 截断之后：index 行宽随它变。runtime_memory 构造 manager 后用同一个
        # planned_swap_geometry 逐项核对实际分配，推导前提不成立时显式报错。
        from myvllm.engine.hybrid.swap import auto_max_checkpoints, planned_swap_geometry

        geometry = planned_swap_geometry(
            config.hf_config,
            config.kvcache_block_size,
            config.kvcache_dtype,
            config.max_model_len,
            config.hybrid_swap_chunk_bytes,
            config.hybrid_state_active_dtype,
        )
        config.hybrid_swap_max_checkpoints = auto_max_checkpoints(
            config.hybrid_swap_host_bytes,
            geometry.page_bytes,
            geometry.gdn_bytes,
            geometry.max_blocks,
            geometry.chunk_blocks,
        )
        logger.info("hybrid_swap_max_checkpoints=None 解析为 %d", config.hybrid_swap_max_checkpoints)
