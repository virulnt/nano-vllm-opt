"""worker 后端安装与模型绑定。

设备能力检查、扩展预编译和进程级配置均在初始化期间完成；每进程只安装一套配置。
"""

from __future__ import annotations

import json

import torch

from myvllm.layers.linear import (
    Linear,
    set_quant_mode,
    set_quantized_module_names,
    set_w8a8_producer_fusion,
)
from myvllm.models.qwen3_5 import Qwen3_5Attention, Qwen3_5ForCausalLM
from myvllm.utils.loader import load_model
from operators.recurrent.gdn.state_format import FLOAT_STATE_DTYPES


def build_and_load_model(config):
    """在调用方已设置 CUDA default dtype/device 后构造并加载模型。"""
    model = Qwen3_5ForCausalLM(config.hf_config)
    load_model(model, config.model, metadata=config.quant_artifact_metadata)
    return model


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


def _check_cute_gemm_support() -> None:
    """在构造 FP8 模型前拒绝缺依赖或架构不兼容的运行环境。"""
    try:
        import cutlass.cute  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("CuTe FP8 GEMM 需要 nvidia-cutlass-dsl==4.6.1") from exc
    if torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("CuTe FP8 GEMM 需要 sm_89+ FP8 tensor core")


def _warmup_cute_gemm(model, config) -> None:
    """graph capture 与首个请求之前，按量化投影的 (N, K) 预编译 CuTe GEMM 会用到的全部组合。

    M 覆盖到 prefill token 预算与 decode / MTP 验证批行数中的较大者；超出这个范围的 M 不会出现在
    前向里。capture 内首次编译会显式报错（见 operators.gemm.fp8.cute.kernel）。
    MTP 层保留 BF16；它的独立 FP8 输出头由 runner 预热，不参与验证 graph。
    """
    if config.quantization != "w8a8_fp8":
        return
    from operators.gemm.fp8.cute import kernel as cute_gemm

    shapes = {
        tuple(module.weight.shape)
        for module in model.modules()
        if isinstance(module, Linear) and module.quantized
    }
    rows_per_seq = 1 + (config.num_speculative_tokens if config.speculative_method == "mtp" else 0)
    max_m = max(config.max_num_batched_tokens, config.max_num_seqs * rows_per_seq)
    built = cute_gemm.warmup(shapes, max_m, out_dtype=config.hf_config.dtype)
    print(
        "CUTE_FP8_GEMM_WARMUP " + json.dumps({"shapes": sorted(shapes), "max_m": max_m, "compiled": built}),
        flush=True,
    )


def install_quantization(config) -> None:
    """在构造 Linear / producer 前安装量化配置，提前校验 FP8 GEMM 依赖。"""
    set_quant_mode(config.quantization)
    # 量化模块集合以产物为准，不能由全局 dtype 推断；BF16 模型使用空集。
    set_quantized_module_names(config.quant_artifact_metadata.quantized_modules if config.quant_artifact_metadata else ())
    set_w8a8_producer_fusion(config.w8a8_producer_fusion)
    if config.quantization == "w8a8_fp8":
        _check_cute_gemm_support()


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
    state = torch.zeros(1, value_heads, head_dim, value_dim, dtype=FLOAT_STATE_DTYPES[config.gdn_state_dtype], device=device)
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
        payload = torch.empty_like(state, dtype=FLOAT_STATE_DTYPES[config.gdn_state_dtype])
        chunk_gated_delta_rule_flashinfer(
            q, q, v, g, beta, state, cu, slots, payload,
            query_lengths=(tokens,),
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
    from operators.quant.cuda import load_extension as load_quant_extension

    load_quant_extension()  # capture 前完成 QKV CUDA 扩展的 JIT。
    model.set_decode_qkv_preprocess_backend("cuda")

    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (12, 0)}:
        raise RuntimeError(f"CUDA GDN decode frontend 只支持 sm_89 / sm_120，当前 sm_{capability[0]}{capability[1]}")
    from operators.recurrent.gdn.cuda import load_extension as load_gdn_extension

    load_gdn_extension()
    _warmup_gdn_decode_frontend(config)
    prefill_conv = config.gdn_prefill_conv_backend
    layers = model.set_gdn_prefill_conv_backend(prefill_conv)
    _warmup_gdn_flashinfer(config)
    core = config.gdn_decode_core_backend
    model.set_gdn_decode_core_backend(core)
    _warmup_gdn_decode_core(config)
    if config.gdn_verify_core_backend == "cute":
        model.set_gdn_verify_core_backend("cute")
    print(
        "GDN_DECODE_FRONTEND "
        + json.dumps(
            {
                "backend": "cuda",
                "core": core,
                "verify_core": config.gdn_verify_core_backend,
                "prefill_conv": prefill_conv,
                "prefill_core": "flashinfer",
                "layers": layers,
                "enforce_eager": enforce_eager,
                "graph_policy": "hybrid-exact-bucket-v1",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return layers
