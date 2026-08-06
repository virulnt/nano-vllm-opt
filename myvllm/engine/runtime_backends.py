"""Worker 进程的 backend 安装与模型 backend 绑定。

这是 preflight 静态校验的运行时续篇：包含 CUDA capability 检查、extension 预编译和
进程级 setter，因此必须在 worker 初始化期间执行；一个 worker 进程只安装一套配置。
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
    set_w8a8_int8_gemm_backend,
    set_w8a8_int8_producer_backend,
    set_w8a8_producer_fusion,
)
from myvllm.layers.quant import set_fp8_quant_backend, set_int8_quant_backend
from myvllm.models.llama import LlamaForCausalLM
from myvllm.models.qwen3 import Qwen3ForCausalLM, set_decode_qkv_preprocess_backend
from myvllm.models.qwen3_5 import Qwen3_5ForCausalLM
from myvllm.utils.loader import load_model
from operators.recurrent.gdn.checkpoint_contracts import QUANTIZED_CHECKPOINT_DTYPES, checkpoint_payload_dtype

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


def _preload_native_gemm_extension(quantization: str | None, int8_backend: str, fp8_backend: str) -> None:
    """按执行方案预构建被显式选中的 native GEMM extension。

    只构建本次真正会走到的那一个：INT8 与 FP8 是互斥的执行方案，`Config` 已保证
    非默认后端只能与对应的 `quantization` 组合，这里不重复校验，也不预防性地把
    两条都编译一遍。
    """
    if quantization == "w8a8_int8":
        if int8_backend == "cuda":
            from operators.gemm.int8.cuda import load_extension
        elif int8_backend == "cutlass":
            from operators.gemm.int8.cutlass import load_extension
        else:
            return
        load_extension()
    elif quantization == "w8a8_fp8":
        if fp8_backend == "cuda":
            from operators.gemm.fp8.cuda import load_extension
        elif fp8_backend == "cutlass":
            from operators.gemm.fp8.cutlass import load_extension
        else:
            return
        load_extension()


def install_process_backends(config) -> None:
    """安装当前 worker 的进程级 backend，并在首次 forward 前预编译 native extension。"""
    set_decode_qkv_preprocess_backend(config.decode_qkv_preprocess_backend)
    if config.decode_qkv_preprocess_backend == "cuda":
        capability = torch.cuda.get_device_capability()
        if capability != (8, 9):
            raise RuntimeError(f"CUDA decode QK preprocess v1 只支持 sm_89，当前 sm_{capability[0]}{capability[1]}")
        # 显式模式必须在模型 warmup 与 graph capture 前完成 extension 构建；import 本身不编译。
        from operators.kv.cuda import load_extension as load_kv_extension

        load_kv_extension()
    set_kv_backend(build_kv_backend(config.kvcache_dtype, config.attention_backend, config.quantized_prefill_backend))
    set_quant_mode(config.quantization)
    # 逐模块是否量化由 artifact 的 `ignore` 决定，不能从 `config.quantization` 这个
    # dtype 反推——同为 w8a8_int8 的不同 compressed-tensors 产物，GDN 投影是否量化
    # 可能不同（RedHatAI 排除、NotaMG 不排除）。未加载 artifact（BF16 直跑）时为空集，
    # 等价于"没有模块被判定为已量化"。
    set_quantized_module_names(config.quant_artifact_metadata.quantized_modules if config.quant_artifact_metadata else ())
    set_w8a8_int8_producer_backend(config.w8a8_int8_producer_backend)
    # 未融合路径的激活量化与 producer 融合核共用同一个后端选择：两者是同一段
    # per-token 量化数学，分开配置只会让“这次跑的到底是哪套 kernel”更难说清。
    set_int8_quant_backend(config.w8a8_int8_producer_backend)
    set_w8a8_fp8_producer_backend(config.w8a8_fp8_producer_backend)
    set_fp8_quant_backend(config.w8a8_fp8_producer_backend)
    set_w8a8_int8_gemm_backend(config.w8a8_int8_gemm_backend)
    set_w8a8_fp8_gemm_backend(config.w8a8_fp8_gemm_backend)
    set_w8a8_producer_fusion(config.w8a8_producer_fusion)
    # 与 decode QK 前处理同理：显式选中的 native backend 在模型构造与 graph capture
    # 前完成 extension 构建，避免首次 forward 把编译（CUTLASS 模板展开尤其慢）计入请求
    # 延迟。构建失败在这里直接抛出，不留到首次 forward 才失败。
    _preload_native_gemm_extension(config.quantization, config.w8a8_int8_gemm_backend, config.w8a8_fp8_gemm_backend)


def _warmup_gdn_decode_frontend(config) -> None:
    """在 graph capture 前以独立 scratch state 触发 native frontend 的首次开销。"""
    from operators.recurrent.gdn.cuda import causal_conv_update_qkv

    hf_config = config.hf_config
    key_heads = hf_config.linear_num_key_heads
    head_dim = hf_config.linear_key_head_dim
    conv_dim = 2 * key_heads * head_dim + hf_config.linear_num_value_heads * hf_config.linear_value_head_dim
    width = hf_config.linear_conv_kernel_dim
    device = torch.device("cuda", torch.cuda.current_device())
    causal_conv_update_qkv(
        torch.zeros(1, conv_dim, dtype=torch.bfloat16, device=device),
        torch.zeros(1, conv_dim, width, dtype=torch.bfloat16, device=device),
        torch.zeros(conv_dim, width, dtype=torch.bfloat16, device=device),
        torch.zeros(1, dtype=torch.int64, device=device),
        num_key_heads=key_heads,
        head_dim=head_dim,
    )
    torch.cuda.synchronize()


def _warmup_gdn_decode_core(config) -> None:
    """在 graph capture 前以独立 scratch pool 触发生产 GatedNorm core 的首次开销。"""
    from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_packed

    hf_config = config.hf_config
    key_heads = hf_config.linear_num_key_heads
    value_heads = hf_config.linear_num_value_heads
    head_dim = hf_config.linear_key_head_dim
    conv_dim = 2 * key_heads * head_dim + value_heads * hf_config.linear_value_head_dim
    device = torch.device("cuda", torch.cuda.current_device())
    value_dim = hf_config.linear_value_head_dim
    # 按活动态格式预热对应模板实例：8-bit 实例各有独立的零 spill 门禁，也要在 capture 前触发。
    quantized_state = config.hybrid_state_active_dtype in QUANTIZED_CHECKPOINT_DTYPES
    state_dtype = (
        checkpoint_payload_dtype(config.hybrid_state_active_dtype) if quantized_state else torch.float32
    )
    state = torch.zeros(1, value_heads, head_dim, value_dim, dtype=state_dtype, device=device)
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


def _warmup_gdn_chunk_export(config) -> None:
    """确认 FLA 派发路径与旁路导出 kernel 复刻的一致，并在服务前完成它的 autotune。

    旁路 kernel 与 FLA 原 kernel 各自 autotune；不预热时第一次导出会在请求里跑完 8 个 config。
    导出目标按 ``hybrid_state_checkpoint_dtype`` 取：INT8 / FP8 旁路是另外的 constexpr 特化（autotune key
    含 ``EXPORT_QUANT`` / ``EXPORT_FP8``），只预热 FP32 版会把它们的编译与调优留到第一个请求里。输入长度取模型
    warmup 的 prefill 长度，与 FLA 自己的调优输入同尺寸。
    """
    from operators.recurrent.gdn.triton.chunk_export import (
        build_export_slot,
        chunk_gated_delta_rule_export_into,
        require_fla_reference_path,
    )

    require_fla_reference_path()
    hf_config = config.hf_config
    # 模型把 q/k repeat_interleave 到 value head 数后再进 FLA（见 Qwen3_5GatedDeltaNet._unfused_frontend）。
    heads = hf_config.linear_num_value_heads
    head_k, head_v = hf_config.linear_key_head_dim, hf_config.linear_value_head_dim
    tokens = max(64, min(config.max_num_batched_tokens, config.max_model_len))
    device = torch.device("cuda", torch.cuda.current_device())
    qk = torch.randn(1, tokens, heads, head_k, dtype=torch.bfloat16, device=device)
    states = torch.zeros(1, heads, head_k, head_v, dtype=torch.float32, device=device)
    if config.hybrid_state_checkpoint_dtype in QUANTIZED_CHECKPOINT_DTYPES:
        export_states = torch.empty(
            1, heads, head_k, head_v, dtype=checkpoint_payload_dtype(config.hybrid_state_checkpoint_dtype), device=device
        )
        export_scales = torch.empty(1, heads, head_v, dtype=torch.float32, device=device)
    else:
        export_states, export_scales = states, None
    chunk_gated_delta_rule_export_into(
        qk,
        qk,
        torch.randn(1, tokens, heads, head_v, dtype=torch.bfloat16, device=device),
        -torch.ones(1, tokens, heads, dtype=torch.float32, device=device),
        torch.full((1, tokens, heads), 0.5, dtype=torch.bfloat16, device=device),
        states.clone(),
        torch.tensor([0, tokens], dtype=torch.long, device=device),
        build_export_slot((tokens + 63) // 64, [(0, 0)], 1, device),
        export_states,
        use_qk_l2norm_in_kernel=True,
        export_scales=export_scales,
    )
    torch.cuda.synchronize()


def bind_model_backends(model, config, enforce_eager: bool) -> int:
    """绑定 GDN frontend 与 decode core，并保留 extension 预热与 capability 日志的初始化顺序。"""
    backend = config.gdn_decode_frontend_backend
    binder = getattr(model, "set_gdn_decode_frontend_backend", None)
    if binder is None:
        if backend != "unfused":
            raise RuntimeError(f"当前模型不支持 gdn_decode_frontend_backend={backend!r}")
        if config.gdn_decode_core_backend != "fla":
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
    model.set_gdn_prefill_conv_backend(prefill_conv)
    if config.hybrid_state_materialization == "in_kernel":
        _warmup_gdn_chunk_export(config)
    core = config.gdn_decode_core_backend
    core_binder = getattr(model, "set_gdn_decode_core_backend", None)
    if core_binder is None:
        if core != "fla":
            raise RuntimeError(f"当前模型不支持 gdn_decode_core_backend={core!r}")
    else:
        if core == "cuda":
            # preflight 已保证 frontend 为 cuda，extension 已在上面构建；重复 load 是 no-op。
            _warmup_gdn_decode_core(config)
        core_binder(core)
    print(
        "GDN_DECODE_FRONTEND "
        + json.dumps(
            {
                "backend": backend,
                "core": core,
                "prefill_conv": prefill_conv,
                "layers": layers,
                "enforce_eager": enforce_eager,
                "graph_policy": "hybrid-exact-bucket-v1",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return layers
