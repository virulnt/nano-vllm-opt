"""worker 后端安装与模型绑定。

设备能力检查、扩展预编译和进程级配置均在初始化期间完成；每进程只安装一套配置。
"""

from __future__ import annotations

import json

import torch

from myvllm.engine.kv.backend import build_kv_backend, set_kv_backend
from myvllm.layers.linear import (
    set_quant_mode,
    set_quantized_module_names,
    set_w8a8_fp8_gemm_backend,
    set_w8a8_fp8_producer_backend,
    set_w8a8_producer_fusion,
)
from myvllm.layers.quant import set_fp8_quant_backend
from myvllm.models.llama import LlamaForCausalLM
from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.models.qwen3_5 import Qwen3_5Attention, Qwen3_5ForCausalLM
from myvllm.utils.loader import load_model
from operators.recurrent.gdn.checkpoint_contracts import (
    FLOAT_STATE_DTYPES,
    QUANTIZED_CHECKPOINT_DTYPES,
    checkpoint_payload_dtype,
)

MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "Qwen3_5ForCausalLM": Qwen3_5ForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
}


def get_model_class(hf_config):
    """按 checkpoint architecture 返回已注册的模型实现。"""
    for arch in getattr(hf_config, "architectures", None) or ():
        if arch in MODEL_REGISTRY:
            return MODEL_REGISTRY[arch]
    raise ValueError(f"暂不支持的模型架构 {getattr(hf_config, 'architectures', None)}，已支持：{list(MODEL_REGISTRY)}")


def build_and_load_model(config):
    """在调用方已设置 CUDA default dtype/device 后构造并加载模型。"""
    model = get_model_class(config.hf_config)(config.hf_config)
    return model, load_model(model, config.model, metadata=config.quant_artifact_metadata)


def build_and_load_mtp(config):
    """投机方法为 MTP 时构造并加载 BF16 MTP draft 层，否则返回 None。

    产物带 ``artifact_manifest.json`` 时逐文件校验 size/sha256；权重集合必须与模块参数
    一一对应，缺失或多余都报错，不允许部分加载后继续。
    """
    if config.speculative_method != "mtp":
        return None
    from pathlib import Path

    from myvllm.models.qwen3_5_mtp import Qwen3_5MTP
    from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest, validate_artifact_files

    root = Path(config.mtp_model)
    manifest_path = root / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        validate_artifact_files(root, load_artifact_manifest(manifest_path))
    mtp = Qwen3_5MTP(config.hf_config)
    report = load_model(mtp, root)
    expected = set()
    for name, _ in mtp.named_parameters():
        sources = ("gate_proj", "up_proj") if ".gate_up_proj." in name else (None,)
        expected.update("mtp." + (name.replace("gate_up_proj", src) if src else name) for src in sources)
    loaded = set(report.loaded)
    if loaded != expected or report.unexpected:
        raise RuntimeError(
            f"MTP 权重集合与模块不一致：missing={sorted(expected - loaded)[:4]}, "
            f"extra={sorted(loaded - expected)[:4]}, unexpected={list(report.unexpected)[:4]}"
        )
    return mtp


def _preload_native_gemm_extension(quantization: str | None, fp8_backend: str | None) -> None:
    """仅预编译本次量化方案选中的 FP8 GEMM 扩展；取值合法性已由 Config 校验。"""
    if quantization != "w8a8_fp8":
        return
    if fp8_backend == "cute":
        # 依赖缺失或架构不足时启动即报错，不回退到 CUDA backend。各 kernel 组合在模型加载后按
        # 投影形状预编译（_warmup_cute_gemm）。
        try:
            import cutlass.cute  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("w8a8_fp8_gemm_backend='cute' 需要 nvidia-cutlass-dsl==4.6.1") from exc
        if torch.cuda.get_device_capability() < (8, 9):
            raise RuntimeError("w8a8_fp8_gemm_backend='cute' 需要 sm_89+ FP8 tensor core")
        return
    from operators.gemm.fp8.cuda import load_extension

    load_extension()


def _warmup_cute_gemm(model, config) -> None:
    """graph capture 与首个请求之前，按量化投影的 (N, K) 预编译 CuTe GEMM 会用到的全部组合。

    M 覆盖到 prefill token 预算与 decode / MTP 验证批行数中的较大者；超出这个范围的 M 不会出现在
    前向里。capture 内首次编译会显式报错（见 operators.gemm.fp8.cute.kernel）。
    MTP 层保留 BF16；它的独立 FP8 输出头由 runner 预热，不参与验证 graph。
    """
    if config.quantization != "w8a8_fp8" or config.w8a8_fp8_gemm_backend != "cute":
        return
    from myvllm.layers.linear import LinearBase
    from operators.gemm.fp8.cute import kernel as cute_gemm

    shapes = {
        tuple(module.weight.shape)
        for module in model.modules()
        if isinstance(module, LinearBase) and module.quantized
    }
    rows_per_seq = 1 + (config.num_speculative_tokens if config.speculative_method == "mtp" else 0)
    max_m = max(config.max_num_batched_tokens, config.max_num_seqs * rows_per_seq)
    built = cute_gemm.warmup(shapes, max_m, out_dtype=config.hf_config.dtype)
    print(
        "CUTE_FP8_GEMM_WARMUP " + json.dumps({"shapes": sorted(shapes), "max_m": max_m, "compiled": built}),
        flush=True,
    )


def install_process_backends(config) -> None:
    """安装当前 worker 的进程级 backend，并在首次 forward 前预编译 native extension。"""
    set_kv_backend(build_kv_backend(config.kvcache_dtype, config.attention_backend, config.quantized_prefill_backend))
    set_quant_mode(config.quantization)
    # 量化模块集合以产物为准，不能由全局 dtype 推断；BF16 模型使用空集。
    set_quantized_module_names(config.quant_artifact_metadata.quantized_modules if config.quant_artifact_metadata else ())
    # 量化后端字段只在对应 quantization 下非 None；None 表示该路径不存在，保持进程级默认（CUDA）。
    # 未融合路径的激活量化与 producer 融合核共用同一个后端选择：两者是同一段
    # per-token 量化数学，分开配置只会让“这次跑的到底是哪套 kernel”更难说清。
    if config.w8a8_fp8_producer_backend is not None:
        set_w8a8_fp8_producer_backend(config.w8a8_fp8_producer_backend)
        set_fp8_quant_backend(config.w8a8_fp8_producer_backend)
    if config.w8a8_fp8_gemm_backend is not None:
        set_w8a8_fp8_gemm_backend(config.w8a8_fp8_gemm_backend)
    set_w8a8_producer_fusion(config.w8a8_producer_fusion)
    # 首次前向 / graph capture 前完成扩展构建，编译失败直接在启动时报错。
    _preload_native_gemm_extension(config.quantization, config.w8a8_fp8_gemm_backend)


def _warmup_gdn_decode_frontend(config) -> None:
    """在 graph capture 前以独立 scratch state 触发 packed conv frontend 的首次开销。

    sm_89 的 decode 走 causal_conv_update_packed + core 两个 kernel；sm_90+ 的 conv 融进 core，
    此时这里只完成 packed 入口一次性的 launch 配置核对，不影响前向。
    """
    from operators.recurrent.gdn.cuda import causal_conv_update_packed

    hf_config = config.hf_config
    key_heads = hf_config.linear_num_key_heads
    head_dim = hf_config.linear_key_head_dim
    conv_dim = 2 * key_heads * head_dim + hf_config.linear_num_value_heads * hf_config.linear_value_head_dim
    width = hf_config.linear_conv_kernel_dim
    device = torch.device("cuda", torch.cuda.current_device())
    causal_conv_update_packed(
        torch.zeros(1, conv_dim, dtype=torch.bfloat16, device=device),
        torch.zeros(1, conv_dim, width, dtype=torch.bfloat16, device=device),
        torch.zeros(conv_dim, width, dtype=torch.bfloat16, device=device),
        torch.zeros(1, dtype=torch.int64, device=device),
    )
    torch.cuda.synchronize()


def _warmup_gdn_decode_core(config) -> None:
    """在 graph capture 前以独立 scratch pool 预热生产 decode core。"""
    from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_packed

    hf_config = config.hf_config
    key_heads = hf_config.linear_num_key_heads
    value_heads = hf_config.linear_num_value_heads
    head_dim = hf_config.linear_key_head_dim
    conv_dim = 2 * key_heads * head_dim + value_heads * hf_config.linear_value_head_dim
    device = torch.device("cuda", torch.cuda.current_device())
    value_dim = hf_config.linear_value_head_dim
    # 每种存储格式有独立的零 spill 门禁，按实际池格式预热。
    state_format = config.hybrid_state_active_dtype
    quantized_state = state_format in QUANTIZED_CHECKPOINT_DTYPES
    state_dtype = checkpoint_payload_dtype(state_format) if quantized_state else FLOAT_STATE_DTYPES[state_format]
    state = torch.zeros(1, value_heads, head_dim, value_dim, dtype=state_dtype, device=device)
    if config.gdn_decode_core_backend == "cute":
        from operators.recurrent.gdn.cute import gdn_decode_core_packed
        from operators.recurrent.gdn.cute.gated_norm import gated_norm

        z = torch.zeros(1, value_heads, value_dim, dtype=torch.bfloat16, device=device)
        raw = torch.empty_like(z)
        gdn_decode_core_packed(
            torch.zeros(1, conv_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(1, 2 * value_heads, dtype=torch.bfloat16, device=device),
            torch.zeros(value_heads, dtype=torch.float32, device=device),
            torch.zeros(value_heads, dtype=torch.bfloat16, device=device),
            state, torch.zeros(1, dtype=torch.int64, device=device), out=raw,
        )
        gated_norm(raw, z, torch.ones(value_dim, dtype=torch.bfloat16, device=device), out=raw, eps=hf_config.rms_norm_eps)
        torch.cuda.synchronize()
        return
    gdn_decode_core_gated_norm_packed(
        torch.zeros(1, conv_dim, dtype=torch.bfloat16, device=device),
        torch.zeros(1, 2 * value_heads, dtype=torch.bfloat16, device=device),
        torch.zeros(1, value_heads, value_dim, dtype=torch.bfloat16, device=device),
        torch.zeros(value_heads, dtype=torch.float32, device=device),
        torch.zeros(value_heads, dtype=torch.bfloat16, device=device),
        state,
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.ones(value_dim, dtype=torch.bfloat16, device=device),
        # 显式 FP32：模型构造期把进程默认 dtype 设成了 BF16。
        state_scale=(
            torch.zeros(1, value_heads, value_dim, dtype=torch.float32, device=device) if quantized_state else None
        ),
        num_key_heads=key_heads,
        head_dim=head_dim,
        norm_eps=hf_config.rms_norm_eps,
    )
    torch.cuda.synchronize()


def _warmup_gdn_flashinfer(config) -> None:
    """服务前编译无导出与检查点导出的 FlashInfer 特化，避免首请求承担 JIT。"""
    from operators.recurrent.gdn.flashinfer_chunk import chunk_gated_delta_rule_flashinfer

    hf = config.hf_config
    heads, dk, dv = hf.linear_num_value_heads, hf.linear_key_head_dim, hf.linear_value_head_dim
    tokens = max(128, min(config.max_num_batched_tokens, config.max_model_len))
    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.randn(1, tokens, hf.linear_num_key_heads, dk, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, tokens, heads, dv, dtype=torch.bfloat16, device=device)
    g = -torch.ones(1, tokens, heads, dtype=torch.float32, device=device)
    beta = torch.full_like(g, 0.5)
    state = torch.zeros(1, heads, dk, dv, device=device, dtype=torch.float32)
    cu = torch.tensor([0, tokens], dtype=torch.int64, device=device)
    chunk_gated_delta_rule_flashinfer(q, q, v, g, beta, state, cu, query_lengths=(tokens,))
    # 单序列无导出在 SM120 会被 FlashInfer 自动路由到 CP，多序列仍走非 CP；两种特化都要提前编译。
    half = tokens // 2
    cu_pair = torch.tensor([0, half, tokens], dtype=torch.int64, device=device)
    chunk_gated_delta_rule_flashinfer(
        q, q, v, g, beta, state.expand(2, -1, -1, -1).contiguous(), cu_pair, query_lengths=(half, tokens - half)
    )
    if config.hybrid_state_materialization == "in_kernel":
        slots = torch.full(((tokens + 63) // 64,), -1, dtype=torch.int32, device=device)
        slots[1] = 0
        state_format = config.hybrid_state_checkpoint_dtype
        quantized = state_format in QUANTIZED_CHECKPOINT_DTYPES
        payload_dtype = checkpoint_payload_dtype(state_format) if quantized else FLOAT_STATE_DTYPES[state_format]
        payload = torch.empty(1, heads, dk, dv, dtype=payload_dtype, device=device)
        scales = torch.empty(1, heads, dv, device=device, dtype=torch.float32) if quantized else None
        chunk_gated_delta_rule_flashinfer(
            q, q, v, g, beta, state, cu, slots, payload,
            export_scales=scales, query_lengths=(tokens,),
        )
    torch.cuda.synchronize()


def bind_qwen35_cute_producers(model, mtp, config) -> None:
    """启动时绑定已解析的 Qwen3.5 producer，不改变普通 decode 的后端选择。"""
    if config.qwen35_qk_norm_rope_backend == "cute":
        from operators.quant.cute import qk_rmsnorm_rope

        for root in (model, mtp):
            if root is None:
                continue
            for module in root.modules():
                if isinstance(module, Qwen3_5Attention):
                    if module.q_norm.eps != module.k_norm.eps:
                        raise ValueError("CuTe Q/K norm 要求 q_norm 与 k_norm 的 eps 相同")
                    module.torch_qk_replacement = qk_rmsnorm_rope
    if config.qwen35_final_rmsnorm_backend == "cute":
        model.model.norm.final_backend = "cute"
        if mtp is not None:
            mtp.norm.final_backend = "cute"
    if config.gdn_prefill_gate_backend == "cute":
        model.set_gdn_prefill_gate_backend("cute")


def bind_model_backends(model, config, enforce_eager: bool) -> int:
    """绑定 GDN frontend 与 decode core，并保留 extension 预热与 capability 日志的初始化顺序。"""
    _warmup_cute_gemm(model, config)
    qkv_binder = getattr(model, "set_decode_qkv_preprocess_backend", None)
    if qkv_binder is not None:
        if config.decode_qkv_preprocess_backend == "cuda":
            from operators.quant.cuda import load_extension as load_quant_extension

            load_quant_extension()  # 服务前完成 JIT，graph capture 时不再编译
        qkv_binder(config.decode_qkv_preprocess_backend)
    elif config.decode_qkv_preprocess_backend != "unfused":
        raise RuntimeError(f"当前模型不支持 decode_qkv_preprocess_backend={config.decode_qkv_preprocess_backend!r}")
    backend = config.gdn_decode_frontend_backend
    binder = getattr(model, "set_gdn_decode_frontend_backend", None)
    if binder is None:
        # 非 GDN 模型：preflight 让 frontend 与 core 都保持 auto，两者都不参与前向。
        if backend != "auto":
            raise RuntimeError(f"当前模型不支持 gdn_decode_frontend_backend={backend!r}")
        if config.gdn_decode_core_backend != "auto":
            raise RuntimeError(f"当前模型不支持 gdn_decode_core_backend={config.gdn_decode_core_backend!r}")
        return 0
    if backend == "cuda":
        capability = torch.cuda.get_device_capability()
        if capability not in {(8, 9), (12, 0)}:
            raise RuntimeError(f"CUDA GDN decode frontend v1 只支持 sm_89 / sm_120，当前 sm_{capability[0]}{capability[1]}")
        from operators.recurrent.gdn.cuda import load_extension as load_gdn_extension

        load_gdn_extension()
        _warmup_gdn_decode_frontend(config)
    layers = binder(backend)
    # 有 decode frontend setter 的模型（Qwen3.5）同样持有 prefill conv setter；两者一起绑定。
    prefill_conv = config.gdn_prefill_conv_backend
    if prefill_conv == "cuda":
        capability = torch.cuda.get_device_capability()
        if capability not in {(8, 9), (12, 0)}:
            raise RuntimeError(f"CUDA GDN prefill conv 只支持 sm_89 / sm_120，当前 sm_{capability[0]}{capability[1]}")
        from operators.recurrent.gdn.cuda import load_extension as load_gdn_extension

        # 服务前完成 JIT 构建，避免首个预填充请求承担编译时间；已构建时是 no-op。
        load_gdn_extension()
    model.set_gdn_prefill_conv_backend(prefill_conv)
    prefill_core = config.gdn_prefill_core_backend
    model.set_gdn_prefill_core_backend(prefill_core)
    _warmup_gdn_flashinfer(config)
    core = config.gdn_decode_core_backend
    core_binder = getattr(model, "set_gdn_decode_core_backend", None)
    if core_binder is None:
        raise RuntimeError("当前模型有 GDN frontend setter 却没有 decode core setter")
    core_binder(core)
    _warmup_gdn_decode_core(config)
    if config.gdn_verify_core_backend == "cute":
        model.set_gdn_verify_core_backend("cute")
    print(
        "GDN_DECODE_FRONTEND "
        + json.dumps(
            {
                "backend": backend,
                "core": core,
                "verify_core": config.gdn_verify_core_backend,
                "prefill_conv": prefill_conv,
                "prefill_core": prefill_core,
                "layers": layers,
                "enforce_eager": enforce_eager,
                "graph_policy": "hybrid-exact-bucket-v1",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return layers
