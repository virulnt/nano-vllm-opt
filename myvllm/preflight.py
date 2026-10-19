"""引擎启动前的配置解析与准入检查。"""

import importlib.util
import json
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from myvllm.engine.kv.quant import (
    KVQuantMode,
    get_kv_quant_mode,
    normalize_kvcache_dtype,
)
from myvllm.quant.mtp_draft_vocab import load_draft_vocab
from myvllm.quant.scheme import FORMAT_TO_EXECUTION_PLAN
from operators.recurrent.gdn.checkpoint_contracts import ACTIVE_STATE_DTYPES, CHECKPOINT_DTYPES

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
    return None


def _cute_gdn_core_error(config: "Config") -> str | None:
    hf = config.hf_config
    geometry = (hf.linear_num_key_heads, hf.linear_num_value_heads, hf.linear_key_head_dim, hf.linear_value_head_dim)
    if hf.dtype is not torch.bfloat16 or config.hybrid_state_active_dtype != "bf16" or geometry != (16, 32, 128, 128):
        return "要求 BF16 模型和活动态，以及 16/32 个 128 维 QK/V heads"
    return None


def _check_qwen35_gdn_backends(config: "Config") -> None:
    """校验 Qwen3.5 GDN 的预填充 / 解码后端；不支持的显式组合直接报错。"""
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
        # 预填充卷积直接拆出连续 Q/K/V 并融合 Q/K L2 归一化：一个 warp 归约一个 head，只支持 128。
        head_dims = (
            getattr(config.hf_config, "linear_key_head_dim", None),
            getattr(config.hf_config, "linear_value_head_dim", None),
        )
        if head_dims != (128, 128):
            raise ValueError(f"gdn_prefill_conv_backend='cuda' 要求 GDN key/value head_dim=128，当前 {head_dims}")

    frontend_error = _cuda_gdn_decode_frontend_error(config)
    if config.gdn_decode_frontend_backend == "auto":
        if frontend_error:
            raise ValueError(f"gdn_decode_frontend_backend='auto' 无可用后端：{frontend_error}")
        config.gdn_decode_frontend_backend = "cuda"
    elif config.gdn_decode_frontend_backend == "cuda" and frontend_error:
        raise ValueError(frontend_error)

    if config.gdn_decode_core_backend == "cute":
        if error := _cute_gdn_core_error(config):
            raise ValueError(f"CuTe GDN decode core {error}")
    else:
        if error := _cuda_gdn_decode_core_error(config):
            raise ValueError(error)
        config.gdn_decode_core_backend = "cuda"


_OPERATOR_BACKEND_ALIASES = {"cuda": "cutlass"}

_OPERATOR_BACKEND_DEFAULTS = {
    "cutlass": {
        "attention_backend": "flashinfer",
        "w8a8_fp8_producer_backend": "cuda",
        "w8a8_fp8_gemm_backend": "cute",
    },
}

_QUANT_SCOPED_BACKEND_FIELDS = {
    "w8a8_fp8_producer_backend": "w8a8_fp8",
    "w8a8_fp8_gemm_backend": "w8a8_fp8",
}


def _auto_gdn_checkpoint_error(config: "Config", feature: str) -> str | None:
    """CPU 层与检查点格式的 auto 解析共用同一组前提：Qwen3.5 且开启前缀缓存。"""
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


def _is_quantized_kv(config: "Config") -> bool:
    return get_kv_quant_mode(config.kvcache_dtype) is KVQuantMode.FP8_PER_TOKEN_HEAD


def _flashinfer_fp8_kv_error(config: "Config", field: str) -> str | None:
    """FlashInfer 的 per-(token, head) scale 布局只接受 FP8 KV。"""
    if config.kvcache_dtype != "fp8_per_token_head":
        return f"{field}='flashinfer' 量化 KV 只支持 fp8_per_token_head，实际 {config.kvcache_dtype!r}"
    if importlib.util.find_spec("flashinfer") is None:
        return f"{field}='flashinfer' 需要安装 flashinfer-python"
    return None


def _validate_quantized_prefill_backend(config: "Config") -> None:
    """解析 / 校验量化 KV 的 prefill 消费端；显式值不满足前提时报错，不做回退。

    原精度 KV 不读这个字段（prefill 跟随 attention_backend），保持原值。
    """
    backend = config.quantized_prefill_backend
    if backend == "flash_attn":
        raise ValueError("quantized_prefill_backend='flash_attn' 已删除（flash-attn 不再是依赖），量化 KV 的 prefill 走 FlashInfer")
    if backend not in ("auto", "flashinfer"):
        raise ValueError(f"quantized_prefill_backend 必须是 'auto' 或 'flashinfer'，实际 {backend!r}")
    if not _is_quantized_kv(config):
        if backend != "auto":
            raise ValueError(f"quantized_prefill_backend={backend!r} 只适用于量化 KV（fp8_per_token_head）")
        return
    if backend == "auto":
        backend = "flashinfer"
        logger.info("quantized_prefill_backend='auto' 解析为 'flashinfer'")
    error = _flashinfer_fp8_kv_error(config, "quantized_prefill_backend")
    if error:
        raise (ImportError if "需要安装" in error else ValueError)(error)
    config.quantized_prefill_backend = backend


def _resolve_operator_backend(config: "Config") -> None:
    """解析 operator preset；显式子配置优先。"""
    requested = config.operator_backend
    config.operator_backend = _OPERATOR_BACKEND_ALIASES.get(requested, requested)

    if config.operator_backend not in _OPERATOR_BACKEND_DEFAULTS:
        raise ValueError(f"operator_backend 必须是 'cutlass' 或输入别名 'cuda'，实际 {requested!r}")

    defaults = _OPERATOR_BACKEND_DEFAULTS[config.operator_backend]
    resolved = {}

    for name, value in defaults.items():
        if getattr(config, name) is not None:
            continue

        # 与当前 quantization 不匹配的量化后端字段保持 None：该路径不存在，进程级 setter 也不会被调用。
        required = _QUANT_SCOPED_BACKEND_FIELDS.get(name)
        if required is not None and config.quantization != required:
            continue

        setattr(config, name, value)
        resolved[name] = value

    logger.info(
        "operator_backend=%r%s 解析为 %s（未列字段为显式值或不适用于 quantization=%r）",
        config.operator_backend,
        f"（由 {requested!r} 规范化）" if requested != config.operator_backend else "",
        resolved,
        config.quantization,
    )


def _qwen35_cute_producer_error(field: str, hf: Any, is_qwen35: bool) -> str | None:
    if not is_qwen35 or hf.dtype != torch.bfloat16:
        return f"{field}='cute' 只支持 BF16 Qwen3.5 text-only"
    if field == "qwen35_qk_norm_rope_backend":
        width = getattr(hf, "head_dim", None)
        rope = getattr(hf, "rope_parameters", None) or {}
        rotary = int(width * rope.get("partial_rotary_factor", 1.0)) if width in (128, 256) else 0
        if not rotary or not (width // 16 <= rotary <= width) or rotary & (rotary - 1):
            return "Qwen3.5 CuTe Q/K norm+RoPE 要求 D=128/256 且 rotary_dim 为 lane 对齐的 2 的幂"
    if field == "qwen35_final_rmsnorm_backend" and not 0 < getattr(hf, "hidden_size", 0) <= 16384:
        return "Qwen3.5 CuTe Final RMSNorm 要求 hidden_size 在 [1, 16384]"
    return None


def _check_qwen35_cute_producers(config: "Config", is_qwen35: bool) -> None:
    fields = ("qwen35_qk_norm_rope_backend", "qwen35_final_rmsnorm_backend", "gdn_prefill_gate_backend")
    for field in fields:
        backend = getattr(config, field)
        if backend not in ("auto", "torch", "cute"):
            raise ValueError(f"{field} 必须是 'auto'、'torch' 或 'cute'")
        if backend == "torch":
            continue
        error = _qwen35_cute_producer_error(field, config.hf_config, is_qwen35)
        if backend == "auto":
            resolved = "torch" if error else "cute"
            setattr(config, field, resolved)
            logger.info("%s='auto' 解析为 %r%s", field, resolved, f"（{error}）" if error else "")
        elif error:
            raise ValueError(error)


def _mtp_fused_draft_head_error(config: "Config") -> str | None:
    if config.mtp_draft_head_quantization != "fp8" or config.hf_config.dtype != torch.bfloat16:
        return "mtp_draft_head_backend='cute_fused' 要求 FP8 draft head + BF16 activation"
    if torch.cuda.get_device_capability(0) not in {(8, 9), (12, 0)}:
        return "mtp_draft_head_backend='cute_fused' 只支持 SM89 或 SM120"
    return None


def _check_speculative(config: "Config", is_qwen35: bool) -> None:
    """校验 MTP 投机配置，并把 MTP 注意力层计入 KV 布局（``hf_config.mtp_kv_layers``）。

    MTP 层与主模型共用 block table，但有自己的一层 K/V；KV 字节数、swap 页几何都经
    ``kv/layout.py`` 的 ``_kv_dims`` 读取这个层数，因此必须在 swap 几何推导之前写入。
    """
    if config.mtp_draft_head_quantization not in ("fp8", "unquantized"):
        raise ValueError("mtp_draft_head_quantization 必须是 'fp8' 或 'unquantized'")
    if config.mtp_draft_head_backend not in ("auto", "separate", "cute_fused"):
        raise ValueError("mtp_draft_head_backend 必须是 'auto'、'separate' 或 'cute_fused'")
    if config.mtp_rejection_backend not in ("auto", "torch", "cute"):
        raise ValueError("mtp_rejection_backend 必须是 'auto'、'torch' 或 'cute'")
    config.hf_config.mtp_kv_layers = 0
    if config.speculative_method is None:
        if config.mtp_draft_cuda_graph:
            raise ValueError("mtp_draft_cuda_graph 需要 speculative_method='mtp'")
        if config.mtp_draft_vocab is not None:
            raise ValueError("mtp_draft_vocab 只在 speculative_method='mtp' 时有效")
        if config.mtp_draft_head_backend == "cute_fused" or config.mtp_rejection_backend == "cute":
            raise ValueError("MTP backend 只在 speculative_method='mtp' 时有效")
        config.mtp_draft_head_backend = "separate"
        config.mtp_rejection_backend = "torch"
        return
    if config.speculative_method != "mtp":
        raise ValueError(f"speculative_method 只支持 None 或 'mtp'，实际 {config.speculative_method!r}")
    if type(config.num_speculative_tokens) is not int or config.num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens 必须是 >= 1 的整数")
    if config.mtp_draft_cuda_graph and (config.enforce_eager or config.num_speculative_tokens < 2):
        raise ValueError("mtp_draft_cuda_graph 要求 enforce_eager=False 且 num_speculative_tokens >= 2")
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
    if config.mtp_draft_head_backend != "separate":
        error = _mtp_fused_draft_head_error(config)
        if config.mtp_draft_head_backend == "auto":
            config.mtp_draft_head_backend = "separate" if error else "cute_fused"
            logger.info(
                "mtp_draft_head_backend='auto' 解析为 %r%s",
                config.mtp_draft_head_backend, f"（{error}）" if error else "",
            )
        elif error:
            raise ValueError(error)
    if config.mtp_rejection_backend == "auto":
        config.mtp_rejection_backend = "cute"
        logger.info("mtp_rejection_backend='auto' 解析为 'cute'")
    if config.mtp_draft_head_quantization == "fp8" and config.hf_config.hidden_size % 16:
        raise ValueError("MTP FP8 draft head 要求 hidden_size 能被 16 整除")
    if config.mtp_draft_vocab is not None:
        load_draft_vocab(config.mtp_draft_vocab, config.hf_config.vocab_size)
    config.hf_config.mtp_kv_layers = 1


def _resolve_gdn_verify_core(config: "Config") -> None:
    backend = config.gdn_verify_core_backend
    if backend == "cuda":
        return
    if config.speculative_method is None:
        config.gdn_verify_core_backend = "cuda"
        return

    reason = _cute_gdn_core_error(config)
    if backend == "auto":
        config.gdn_verify_core_backend = "cuda" if reason else "cute"
        logger.info(
            "gdn_verify_core_backend='auto' 解析为 %r%s",
            config.gdn_verify_core_backend,
            f"（{reason}）" if reason else "",
        )
    elif reason:
        raise ValueError(f"CuTe GDN Verify {reason}")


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

    if config.kvcache_dtype in ("int8", "int8_per_token_head"):
        raise ValueError(f"INT8 KV 已删除，kvcache_dtype 只支持 'fp16' 或 'fp8_per_token_head'，实际 {config.kvcache_dtype!r}")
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
    if config.gdn_decode_frontend_backend not in ("auto", "cuda"):
        raise ValueError("gdn_decode_frontend_backend 必须是 'auto' 或 'cuda'")
    if config.gdn_verify_core_backend == "cute_sm120":
        config.gdn_verify_core_backend = "cute"
        logger.info("gdn_verify_core_backend='cute_sm120' 是 'cute' 的兼容别名")
    if config.gdn_verify_core_backend not in ("auto", "cuda", "cute"):
        raise ValueError("gdn_verify_core_backend 必须是 'auto'、'cuda' 或 'cute'")
    if config.gdn_verify_core_backend == "cute" and config.speculative_method != "mtp":
        raise ValueError("CuTe GDN Verify 要求 speculative_method='mtp'")
    if config.gdn_decode_core_backend not in ("auto", "cuda", "cute"):
        raise ValueError("gdn_decode_core_backend 必须是 'auto'、'cuda' 或 'cute'")
    if config.gdn_prefill_conv_backend not in ("torch", "cuda"):
        raise ValueError("gdn_prefill_conv_backend 必须是 'torch' 或 'cuda'")
    if config.gdn_prefill_core_backend != "flashinfer":
        raise ValueError("gdn_prefill_core_backend 必须是 'flashinfer'")

    if config.quantization in ("w8a8", "w8a8_int8"):
        raise ValueError(f"W8A8 INT8 已删除，quantization 只支持 None 或 'w8a8_fp8'，实际 {config.quantization!r}")
    if config.quantization not in (None, "w8a8_fp8"):
        raise ValueError(f"quantization 必须是 None 或 'w8a8_fp8'（compressed-tensors 产物），实际 {config.quantization!r}")

    # 先从 artifact 顶层格式推导量化执行方案，再解析 operator preset：preset 里 W8A8 相关字段
    # 只对匹配的 quantization 生效，放在推导之前会让未显式传 quantization 的 FP8 产物拿不到默认后端。
    config_path = os.path.join(config.model, "config.json")
    try:
        with open(config_path, encoding="utf-8") as handle:
            raw_quant = json.load(handle).get("quantization_config")
    except (OSError, json.JSONDecodeError, AttributeError):
        raw_quant = None

    detected_plan = None
    if isinstance(raw_quant, dict) and raw_quant.get("quant_method") == "compressed-tensors":
        if raw_quant.get("format") == "int-quantized":
            raise ValueError("W8A8 INT8（compressed-tensors int-quantized）产物已不再支持，只接受 float-quantized FP8 产物")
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

    # 自研 FP16/BF16 FlashAttention、flash-attn 与自研 FP8 分页 decode 均已删除，attention 只剩 FlashInfer。
    if config.attention_backend in ("flash_attn", "cuda"):
        raise ValueError(f"attention_backend={config.attention_backend!r} 已删除，attention 只支持 'flashinfer'")
    if config.attention_backend != "flashinfer":
        raise ValueError(f"attention_backend 只支持 'flashinfer'，实际 {config.attention_backend!r}")
    if _is_quantized_kv(config):
        error = _flashinfer_fp8_kv_error(config, "attention_backend")
        if error:
            raise (ImportError if "需要安装" in error else ValueError)(error)
    elif importlib.util.find_spec("flashinfer") is None:
        raise ImportError("attention_backend='flashinfer' 需要安装 flashinfer-python")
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
    if config.hybrid_state_active_dtype is not None and config.hybrid_state_active_dtype not in ACTIVE_STATE_DTYPES:
        raise ValueError(f"hybrid_state_active_dtype 必须是 {ACTIVE_STATE_DTYPES} 之一或 None")

    if config.hybrid_swap_chunk_bytes < 1:
        raise ValueError("hybrid_swap_chunk_bytes 必须 >= 1")
    if config.hybrid_swap_host_bytes is not None:
        if type(config.hybrid_swap_host_bytes) is not int:
            raise TypeError("hybrid_swap_host_bytes 必须为正整数或 None")
        if config.hybrid_swap_host_bytes < 1:
            raise ValueError("hybrid_swap_host_bytes 必须为正整数或 None")

    if type(config.w8a8_producer_fusion) is not bool:
        raise TypeError("w8a8_producer_fusion 必须是 bool")
    # 量化后端字段只在对应 quantization 下有值（preflight 解析或显式给出），其余保持 None。
    allowed = {
        "w8a8_fp8_producer_backend": ("cuda",),
        "w8a8_fp8_gemm_backend": ("cute", "cuda"),
    }
    if config.w8a8_fp8_gemm_backend == "cutlass":
        raise ValueError("w8a8_fp8_gemm_backend='cutlass' 已删除（CUTLASS 2.x extension），FP8 GEMM 默认走 'cute'")
    for name, choices in allowed.items():
        value = getattr(config, name)
        if value is None:
            continue
        if value not in choices:
            raise ValueError(f"{name} 必须是 {' 或 '.join(repr(c) for c in choices)}，实际 {value!r}")
        required = _QUANT_SCOPED_BACKEND_FIELDS[name]
        if config.quantization != required:
            raise ValueError(f"{name} 只能与 quantization={required!r} 一起使用")

    if config.quantization == "w8a8_fp8":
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

    if config.hybrid_state_active_dtype is None:
        config.hybrid_state_active_dtype = "bf16" if is_qwen35 else "fp32"
        logger.info("hybrid_state_active_dtype=None 解析为 %r", config.hybrid_state_active_dtype)

    if config.hybrid_state_checkpoint_dtype is None:
        error = _auto_gdn_checkpoint_error(config, "GDN checkpoint 格式")
        config.hybrid_state_checkpoint_dtype = "fp32" if error else "bf16"
        logger.info(
            "hybrid_state_checkpoint_dtype=None 解析为 %r%s",
            config.hybrid_state_checkpoint_dtype,
            f"（{error}）" if error else "",
        )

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

        # attention_backend 取值与页长约束已在上面按 KV dtype 统一校验。
        if config.kvcache_dtype not in ("fp16", "fp8_per_token_head"):
            unsupported.append("kvcache_dtype 仅支持 'fp16' 或 'fp8_per_token_head'")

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
        if config.hybrid_state_active_dtype != "bf16":
            unsupported.append("hybrid_state_active_dtype 固定为 'bf16'")
        if config.enable_prefix_cache and config.hybrid_state_checkpoint_dtype != "bf16":
            unsupported.append("hybrid_state_checkpoint_dtype 固定为 'bf16'")
        if config.hybrid_state_checkpoint_dtype != "fp32" and not config.enable_prefix_cache:
            unsupported.append(
                f"hybrid_state_checkpoint_dtype={config.hybrid_state_checkpoint_dtype!r} 要求 enable_prefix_cache=True"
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
    elif config.gdn_decode_frontend_backend == "cuda" or config.gdn_decode_core_backend == "cute":
        raise ValueError("GDN decode backend 只支持 Qwen3.5 text-only")
    elif config.gdn_decode_core_backend == "cuda":
        # 非 GDN 模型用 auto 标记未绑定 core，避免默认 CUDA 被误当成需要绑定的后端。
        config.gdn_decode_core_backend = "auto"
        logger.info("非 GDN 模型不使用 gdn_decode_core_backend='cuda'")

    # decode 的 Q/K norm + RoPE 融合只有 Qwen3.5 的 CUDA 实现（operators.quant.cuda.qk_rmsnorm_rope）：
    # Qwen3.5 上 auto 解析为 cuda，其余模型解析为 unfused；显式 cuda 用在别的模型上报错。
    if config.decode_qkv_preprocess_backend == "auto":
        config.decode_qkv_preprocess_backend = "cuda" if is_qwen35 else "unfused"
    elif config.decode_qkv_preprocess_backend == "cuda" and not is_qwen35:
        raise ValueError("decode_qkv_preprocess_backend='cuda' 只支持 Qwen3.5 text-only")

    config.max_model_len = min(
        config.max_model_len,
        config.hf_config.max_position_embeddings,
    )

    _check_qwen35_cute_producers(config, is_qwen35)
    _check_speculative(config, is_qwen35)
    _resolve_gdn_verify_core(config)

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
