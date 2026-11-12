"""引擎启动前的配置解析与准入检查。"""

import importlib.util
import json
import logging
import os
from typing import TYPE_CHECKING

import torch
from transformers import AutoConfig

from myvllm.config import normalize_kvcache_dtype
from operators.common.device import require_rtx5090
from quant.compressed_tensors import inspect_quant_artifact

if TYPE_CHECKING:
    from myvllm.config import Config

logger = logging.getLogger("myvllm.config")

HYBRID_STATE_HOST_BYTES_AUTO = 2 * 2**30
HYBRID_SWAP_HOST_BYTES_AUTO = 2 * 2**30


def _check_qwen35_gdn_backends(config: "Config") -> None:
    """校验 Qwen3.5 GDN 的预填充 / 解码后端；不支持的显式组合直接报错。"""
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as flashinfer_chunk
    except ImportError as exc:
        raise ValueError("Qwen3.5 GDN 预填充需要可导入的 FlashInfer（flashinfer-python）") from exc
    if not callable(flashinfer_chunk):
        raise TypeError("FlashInfer 缺少可调用的 chunk_gated_delta_rule 接口")

    hf = config.hf_config
    geometry = tuple(getattr(hf, name, None) for name in (
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim",
    ))
    if geometry != (16, 32, 128, 128, 4) or hf.dtype != torch.bfloat16:
        raise ValueError(f"CuTe GDN 要求 BF16、16/32 heads、128/128/4，当前 {geometry}, {hf.dtype}")


def _resolve_gdn_checkpoints(config: "Config") -> None:
    prefix = config.enable_prefix_cache
    unsupported = []
    if config.hybrid_state_host_bytes is None:
        config.hybrid_state_host_bytes = HYBRID_STATE_HOST_BYTES_AUTO if prefix else 0
        logger.info("hybrid_state_host_bytes=None 解析为 %d", config.hybrid_state_host_bytes)
    elif config.hybrid_state_host_bytes and not prefix:
        unsupported.append("hybrid_state_host_bytes 要求 enable_prefix_cache=True")

    from myvllm.engine.hybrid.prefix import GDN_CHUNK_SIZE

    # 自动配置降级到 step_end；显式请求 in_kernel 则报告同一组未满足的条件。
    missing = []
    if config.hf_config.linear_conv_kernel_dim > GDN_CHUNK_SIZE:
        missing.append(f"linear_conv_kernel_dim <= {GDN_CHUNK_SIZE}")
    if not prefix:
        missing.append("enable_prefix_cache=True")
    if config.max_num_batched_tokens < 64:
        missing.append("max_num_batched_tokens >= 64")
    if config.hybrid_state_materialization is None:
        config.hybrid_state_materialization = "step_end" if missing else "in_kernel"
        logger.info("hybrid_state_materialization=None 解析为 %r", config.hybrid_state_materialization)
    elif config.hybrid_state_materialization == "in_kernel":
        unsupported.extend(f"hybrid_state_materialization='in_kernel' 要求 {condition}" for condition in missing)
    if unsupported:
        raise ValueError("Qwen3.5 text-only 配置不受支持：" + "；".join(unsupported))


def _check_qwen35_cute_producers(config: "Config") -> None:
    hf = config.hf_config
    width = getattr(hf, "head_dim", None)
    rope = getattr(hf, "rope_parameters", None) or {}
    rotary = int(width * rope.get("partial_rotary_factor", 1.0)) if width in (128, 256) else 0
    if not rotary or not (width // 16 <= rotary <= width) or rotary & (rotary - 1):
        raise ValueError("CuTe Q/K norm+RoPE 要求 D=128/256 且 rotary_dim 为 lane 对齐的 2 的幂")
    if not 0 < getattr(hf, "hidden_size", 0) <= 16384:
        raise ValueError("CuTe Final RMSNorm 要求 hidden_size 在 [1, 16384]")


def _check_speculative(config: "Config") -> None:
    """校验 MTP 投机配置，并把 MTP 注意力层计入 KV 布局（``hf_config.mtp_kv_layers``）。

    MTP 层与主模型共用 block table，但有自己的一层 K/V；KV 字节数、swap 页几何都经
    ``kv/layout.py`` 的 ``_kv_dims`` 读取这个层数，因此必须在 swap 几何推导之前写入。
    """
    if config.mtp_draft_head_quantization != "fp8":
        raise ValueError("mtp_draft_head_quantization 只支持 'fp8'")
    if config.mtp_draft_head_backend not in ("auto", "separate", "cute_fused"):
        raise ValueError("mtp_draft_head_backend 必须是 'auto'、'separate' 或 'cute_fused'")
    config.hf_config.mtp_kv_layers = 0
    if config.speculative_method is None:
        if config.mtp_draft_cuda_graph:
            raise ValueError("mtp_draft_cuda_graph 需要 speculative_method='mtp'")
        if config.mtp_draft_vocab is not None:
            raise ValueError("mtp_draft_vocab 只在 speculative_method='mtp' 时有效")
        if config.mtp_draft_head_backend == "cute_fused":
            raise ValueError("MTP backend 只在 speculative_method='mtp' 时有效")
        config.mtp_draft_head_backend = "separate"
        return
    if config.speculative_method != "mtp":
        raise ValueError(f"speculative_method 只支持 None 或 'mtp'，实际 {config.speculative_method!r}")
    if type(config.num_speculative_tokens) is not int or config.num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens 必须是 >= 1 的整数")
    if config.mtp_draft_cuda_graph and (config.enforce_eager or config.num_speculative_tokens < 2):
        raise ValueError("mtp_draft_cuda_graph 要求 enforce_eager=False 且 num_speculative_tokens >= 2")
    if getattr(config.hf_config, "mtp_num_hidden_layers", 0) != 1:
        raise ValueError(
            f"speculative_method='mtp' 要求 mtp_num_hidden_layers=1，当前 {getattr(config.hf_config, 'mtp_num_hidden_layers', 0)}"
        )
    if config.mtp_model is None or not os.path.isfile(os.path.join(config.mtp_model, "mtp.safetensors")):
        raise ValueError("speculative_method='mtp' 需要 mtp_model 指向含 mtp.safetensors 的目录")
    if config.kvcache_dtype != "fp8":
        raise ValueError(
            f"speculative_method='mtp' 要求 kvcache_dtype='fp8'，当前 {config.kvcache_dtype!r}"
        )
    hf = config.hf_config
    require_rtx5090(0)
    if hf.dtype != torch.bfloat16:
        raise ValueError("MTP BF16 CuTe Target Verify 要求 BF16 模型")
    if not (0 < hf.vocab_size < 2**31 and hf.vocab_size % 8 == 0
            and 0 < hf.hidden_size < 2**31 and hf.hidden_size % 16 == 0):
        raise ValueError("MTP BF16 CuTe Target Verify 要求 vocab_size、hidden_size 分别是 8、16 的正倍数且在 int32 范围内")
    if config.mtp_draft_head_backend == "auto":
        config.mtp_draft_head_backend = "cute_fused"
        logger.info("mtp_draft_head_backend='auto' 解析为 'cute_fused'")
    if config.mtp_draft_vocab is not None:
        from myvllm.models.mtp_vocab import load_draft_vocab

        config.mtp_draft_vocab_ids = tuple(load_draft_vocab(config.mtp_draft_vocab, config.hf_config.vocab_size))
    config.hf_config.mtp_kv_layers = 1


def _accepts_keywords(fn, *names):
    from inspect import Parameter, signature

    if not callable(fn):
        return False
    try:
        params = signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(name in params and params[name].kind != Parameter.POSITIONAL_ONLY for name in names)


def _compatible_fi_attention(fi):
    for wrapper, paged, decode in (
        ("BatchPrefillWithRaggedKVCacheWrapper", False, False),
        ("BatchPrefillWithPagedKVCacheWrapper", True, False),
        ("BatchDecodeWithPagedKVCacheWrapper", True, True),
    ):
        cls = getattr(fi, wrapper, None)
        init = ("kv_layout", "backend") + (("use_tensor_cores",) if decode else ())
        plan = ("q_data_type", "kv_data_type", "sm_scale") + (("seq_lens",) if decode else ("causal",))
        if paged:
            plan += ("use_token_head_sf",)
        if not (_accepts_keywords(cls, *init) and _accepts_keywords(getattr(cls, "plan", None), *plan)
                and callable(getattr(cls, "reset_workspace_buffer", None)) and callable(getattr(cls, "run", None))):
            return False
    return True


def _resolve_execution_backend(config) -> None:
    if config.execution_backend not in ("auto", "generic", "rtx5090"):
        raise ValueError("execution_backend 必须是 auto、generic 或 rtx5090")
    if not torch.cuda.is_available():
        raise RuntimeError("推理引擎需要 CUDA GPU")
    cap = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    if config.execution_backend == "auto":
        config.execution_backend = "rtx5090" if cap == (12, 0) and name == "NVIDIA GeForce RTX 5090" else "generic"
    if config.execution_backend == "rtx5090":
        require_rtx5090(0)
        if importlib.util.find_spec("flashinfer") is None:
            raise ImportError("RTX 5090 优化路径需要 flashinfer-python；可显式选择 generic")
        logger.info("rtx5090 (%s): attention/GDN prefill=FlashInfer, GDN decode/FP8 GEMM=CuTe", name)
        return
    if config.enforce_eager is False or config.speculative_method is not None:
        raise ValueError("generic 只支持 eager 基础推理，不支持 CUDA Graph 或 MTP")
    config.enforce_eager = True
    config.flashinfer_attention = config.flashinfer_gdn = False
    hf = config.hf_config
    if cap >= (8, 0) and hf.dtype in (torch.bfloat16, torch.float16):
        try:
            import flashinfer
        except (ImportError, OSError) as exc:
            logger.warning("FlashInfer 不可用，使用 Torch: %s", exc)
        else:
            # 通用路径只启用已知的 FA2 NHD 原精度组合；FP8 KV 由 Torch 按页反量化。
            config.flashinfer_attention = (
                hf.head_dim in (64, 128, 256) and config.kvcache_dtype == "bf16"
                and _compatible_fi_attention(flashinfer)
            )
            if (cap in ((8, 9), (12, 0)) and hf.dtype == torch.bfloat16
                    and (hf.linear_num_key_heads, hf.linear_num_value_heads, hf.linear_key_head_dim,
                         hf.linear_value_head_dim) == (16, 32, 128, 128)):
                try:
                    from flashinfer.gdn_prefill import chunk_gated_delta_rule
                except (ImportError, OSError) as exc:
                    logger.warning("FlashInfer GDN 不可用，使用 Torch: %s", exc)
                else:
                    config.flashinfer_gdn = _accepts_keywords(
                        chunk_gated_delta_rule, "g", "beta", "output", "initial_state", "output_state",
                        "output_final_state", "cu_seqlens", "cu_seqlens_cpu", "use_qk_l2norm_in_kernel",
                        "use_gate_in_kernel", "A_log", "dt_bias", "beta_is_logit", "gate_domain", "use_cp", "backend",
                    )
    logger.warning("generic eager (%s): attention=%s, GDN prefill=%s, GDN decode/Linear=Torch", name,
                   "FlashInfer" if config.flashinfer_attention else "Torch",
                   "FlashInfer" if config.flashinfer_gdn else "Torch")


def run_preflight(config: "Config") -> None:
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
        raise ValueError(f"INT8 KV 已删除，kvcache_dtype 只支持 'bf16' 或 'fp8'，实际 {config.kvcache_dtype!r}")
    canonical = normalize_kvcache_dtype(config.kvcache_dtype)
    if canonical != config.kvcache_dtype:
        logger.info(
            "kvcache_dtype %r 规范化为 %r",
            config.kvcache_dtype,
            canonical,
        )
        config.kvcache_dtype = canonical

    if config.quantization in ("w8a8", "w8a8_int8"):
        raise ValueError(f"W8A8 INT8 已删除，quantization 只支持 None 或 'w8a8_fp8'，实际 {config.quantization!r}")
    if config.quantization not in (None, "w8a8_fp8"):
        raise ValueError(f"quantization 必须是 None 或 'w8a8_fp8'（compressed-tensors 产物），实际 {config.quantization!r}")

    # 自动检测 compressed-tensors 产物；加载器随后同时校验存储编码与量化粒度。
    config_path = os.path.join(config.model, "config.json")
    try:
        with open(config_path, encoding="utf-8") as handle:
            raw_quant = json.load(handle).get("quantization_config")
    except (OSError, json.JSONDecodeError, AttributeError):
        raw_quant = None

    if isinstance(raw_quant, dict) and raw_quant.get("quant_method") == "compressed-tensors":
        if raw_quant.get("format") == "int-quantized":
            raise ValueError("W8A8 INT8（compressed-tensors int-quantized）产物已不再支持，只接受 float-quantized FP8 产物")
        config.quantization = "w8a8_fp8"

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
    if config.gdn_state_dtype != "bf16":
        raise ValueError("gdn_state_dtype 当前仅支持 BF16；FP32 尚未通过端到端验证")

    if config.hybrid_swap_chunk_bytes < 1:
        raise ValueError("hybrid_swap_chunk_bytes 必须 >= 1")
    if config.hybrid_swap_host_bytes is not None:
        if type(config.hybrid_swap_host_bytes) is not int:
            raise TypeError("hybrid_swap_host_bytes 必须为正整数或 None")
        if config.hybrid_swap_host_bytes < 1:
            raise ValueError("hybrid_swap_host_bytes 必须为正整数或 None")

    if type(config.w8a8_producer_fusion) is not bool:
        raise TypeError("w8a8_producer_fusion 必须是 bool")
    if config.quantization == "w8a8_fp8":
        config.quant_artifact_metadata = inspect_quant_artifact(config.model)
    elif not config.w8a8_producer_fusion:
        raise ValueError("w8a8_producer_fusion 只能用于 W8A8 quantization")

    loaded_hf_config = AutoConfig.from_pretrained(config.model)
    if getattr(loaded_hf_config, "model_type", None) == "qwen3_5":
        config.hf_config = loaded_hf_config.text_config
        config.hf_config.architectures = ["Qwen3_5ForCausalLM"]
    else:
        config.hf_config = loaded_hf_config

    if type(config.enable_prefix_cache) is not bool:
        raise TypeError("enable_prefix_cache 必须是 bool")

    architectures = getattr(config.hf_config, "architectures", None)
    if "Qwen3_5ForCausalLM" not in (architectures or ()):
        raise ValueError(f"推理引擎仅支持 Qwen3.5 text-only，实际架构为 {architectures!r}")

    _resolve_execution_backend(config)
    # 先解析 auto，再执行能力矩阵校验。
    if config.enforce_eager is None:
        config.enforce_eager = False
        logger.info("enforce_eager=None 解析为 False")

    _resolve_gdn_checkpoints(config)

    if config.preemption_recovery == "auto":
        config.preemption_recovery = "hybrid_swap"
        logger.info("preemption_recovery='auto' 解析为 'hybrid_swap'")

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

    if config.execution_backend == "rtx5090":
        _check_qwen35_gdn_backends(config)
        _check_qwen35_cute_producers(config)

    config.max_model_len = min(
        config.max_model_len,
        config.hf_config.max_position_embeddings,
    )

    _check_speculative(config)

    if config.preemption_recovery == "hybrid_swap" and config.hybrid_swap_max_checkpoints is None:
        # 放在 max_model_len 截断之后：index 行宽随它变。memory 构造 manager 后用同一个
        # planned_swap_geometry 逐项核对实际分配，推导前提不成立时显式报错。
        from myvllm.engine.hybrid.swap import auto_max_checkpoints, planned_swap_geometry

        geometry = planned_swap_geometry(
            config.hf_config,
            config.kvcache_block_size,
            config.kvcache_dtype,
            config.max_model_len,
            config.hybrid_swap_chunk_bytes,
            config.gdn_state_dtype,
        )
        config.hybrid_swap_max_checkpoints = auto_max_checkpoints(
            config.hybrid_swap_host_bytes,
            geometry.page_bytes,
            geometry.gdn_bytes,
            geometry.max_blocks,
            geometry.chunk_blocks,
        )
        logger.info("hybrid_swap_max_checkpoints=None 解析为 %d", config.hybrid_swap_max_checkpoints)
