"""正式批次前的执行路径核对：用 benchmark 的真实臂配置加载 27B，确认解析结果、张量格式与实际 kernel。

臂取 ``benchmark.orchestrator.arm_engine_kwargs("table2", "gpu_only")``（最终 FP8 栈 + prefix cache），
与正式批次同一展开函数，避免核对的配置与跑的配置不是一份。三层核对：

1. ``Config`` 解析：W8A8 FP8 权重、FP8 KV、CUDA attention / GDN / producer、CUTLASS GEMM、prefill 走
   flash-attn、GDN prefill conv 走 FLA、活动递归状态与快照 INT8、in_kernel 导出；
2. 实际分配的张量：线性层权重 float8_e4m3fn、KV payload float8_e4m3fn、GDN 活动池 int8 + FP32 缩放因子；
3. profiler 里实际执行的 kernel：3000-token prompt 在 2048 预算下分两块，第二块覆盖「反量化 + flash-attn
   分页 prefill」；decode 覆盖 INT8 state 的 decode core、FP8 paged decode 与 CUTLASS FP8 GEMM，并检查
   没有落到旧量化 prefill kernel 或 FLA 的 decode 递推。

    uv run --no-sync --with ninja python scripts/sm120_stack_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = {
    "bf16_model": "/root/autodl-tmp/models/Qwen3.5-27B",
    "fp8_model": "/root/autodl-tmp/models/Qwen3.5-27B-W8A8-FP8",
}
EXPECTED_CONFIG = {
    "quantization": "w8a8_fp8",
    "kvcache_dtype": "fp8_per_token_head",
    "attention_backend": "cuda",
    "quantized_prefill_backend": "flash_attn",
    "gdn_prefill_conv_backend": "fla",
    "gdn_decode_frontend_backend": "cuda",
    "gdn_decode_core_backend": "cuda",
    "w8a8_producer_fusion": True,
    "w8a8_fp8_producer_backend": "cuda",
    "w8a8_fp8_gemm_backend": "cutlass",
    "hybrid_state_active_dtype": "int8",
    "hybrid_state_checkpoint_dtype": "int8",
    "hybrid_state_materialization": "in_kernel",
    "enable_prefix_cache": True,
    "enforce_eager": False,
}
# (阶段, 说明, kernel 名需同时包含的子串)
REQUIRED_KERNELS = (
    ("prefill", "flash-attn 前向", ("flash_fwd",)),
    ("prefill", "8-bit KV 反量化页（分页 prefill）", ("materialize_kernel",)),
    ("prefill", "FLA chunk gated delta rule", ("chunk_gated_delta_rule",)),
    ("prefill", "CUTLASS FP8 GEMM", ("cutlass", "e4m3")),
    ("decode", "GDN decode core（INT8 state 实例）", ("gdn_decode_core_kernel", "GdnEpilogue)1, true>")),
    ("decode", "FP8 paged decode attention", ("paged_decode_quantized", "e4m3")),
    ("decode", "CUTLASS FP8 GEMM", ("cutlass", "e4m3")),
)
FORBIDDEN_KERNELS = (
    ("prefill", "旧 CUDA 量化分页 prefill（应已由 flash-attn 取代）", ("paged_prefill_quantized_kernel",)),
    ("decode", "FLA decode 递推（应走 CUDA decode core）", ("fused_recurrent",)),
    ("decode", "FP32 state 的 decode core 实例", ("gdn_decode_core_kernel", "GdnEpilogue)1, false>")),
)


def kernel_names(prof) -> list[str]:
    return [
        event.name()
        for event in prof.profiler.kineto_results.events()
        if event.device_type().name == "CUDA" and not event.is_user_annotation()
    ]


def main() -> int:
    from torch.profiler import ProfilerActivity, profile

    from benchmark.orchestrator import arm_engine_kwargs
    from myvllm import LLM, SamplingParams

    model, kwargs = arm_engine_kwargs("table2", "gpu_only", models=MODELS)
    kwargs.update(max_num_seqs=4, max_model_len=8192, max_num_batched_tokens=2048, gpu_memory_utilization=0.9)
    print(f"model = {model}\nkwargs = {kwargs}\n", flush=True)
    llm = LLM(model, **kwargs)
    config = llm.config
    failures: list[str] = []

    print("== Config 解析结果")
    for field, expected in EXPECTED_CONFIG.items():
        actual = getattr(config, field)
        ok = actual == expected
        print(f"  [{'OK ' if ok else 'BAD'}] {field} = {actual!r}" + ("" if ok else f"（期望 {expected!r}）"))
        if not ok:
            failures.append(f"{field}={actual!r}，期望 {expected!r}")

    print("\n== 实际张量")
    model_module = llm.worker.model
    weight_dtypes = sorted({str(p.dtype) for n, p in model_module.named_parameters() if n.endswith("proj.weight")})
    print(f"  线性层权重 dtype: {weight_dtypes}")
    if "torch.float8_e4m3fn" not in weight_dtypes:
        failures.append(f"线性层权重不含 float8_e4m3fn：{weight_dtypes}")
    gdn = next(m for m in model_module.modules() if hasattr(m, "recurrent_state_cache"))
    attn_kv = next((m.k_cache for m in model_module.modules() if hasattr(m, "k_cache") and m.k_cache.numel()), None)
    print(f"  KV payload dtype: {None if attn_kv is None else attn_kv.dtype}")
    if attn_kv is None or attn_kv.dtype != torch.float8_e4m3fn:
        failures.append(f"KV payload 不是 float8_e4m3fn：{None if attn_kv is None else attn_kv.dtype}")
    print(
        f"  GDN 活动递归状态: {gdn.recurrent_state_cache.dtype} {tuple(gdn.recurrent_state_cache.shape)}，"
        f"缩放因子 {gdn.recurrent_scale_cache.dtype} {tuple(gdn.recurrent_scale_cache.shape)}"
    )
    if gdn.recurrent_state_cache.dtype != torch.int8 or gdn.recurrent_scale_cache.dtype != torch.float32:
        failures.append("GDN 活动递归状态不是 int8 + FP32 缩放因子")

    print("\n== 实际 kernel")
    prompt = torch.randint(100, llm.tokenizer.vocab_size - 100, (3000,), generator=torch.Generator().manual_seed(0))
    llm.add_request(prompt.tolist(), SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True))
    phases: dict[str, list[str]] = {"prefill": [], "decode": []}
    steps = 0
    while not llm.is_finished():
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _, prefill_tokens, _ = llm.step()
            torch.cuda.synchronize()
        steps += 1
        # 前几个 decode 步可能触发 graph capture，只从第 4 步起统计 decode，保证看到的是 replay。
        if prefill_tokens:
            phases["prefill"].extend(kernel_names(prof))
        elif steps >= 4:
            phases["decode"].extend(kernel_names(prof))
    print(f"  prefill kernel 数 {len(phases['prefill'])}，decode kernel 数 {len(phases['decode'])}")

    for phase, label, needles in REQUIRED_KERNELS:
        hits = [n for n in phases[phase] if all(x in n for x in needles)]
        print(f"  [{'OK ' if hits else 'BAD'}] {phase:7s} 应出现 {label}" + (f"：{hits[0][:100]}" if hits else ""))
        if not hits:
            failures.append(f"{phase} 未出现 {label}")
    for phase, label, needles in FORBIDDEN_KERNELS:
        hits = [n for n in phases[phase] if all(x in n for x in needles)]
        print(f"  [{'OK ' if not hits else 'BAD'}] {phase:7s} 不应出现 {label}" + (f"：{hits[0][:100]}" if hits else ""))
        if hits:
            failures.append(f"{phase} 出现了 {label}")

    llm.exit()
    print(f"\nstack check: {'PASS' if not failures else 'FAIL'}")
    for failure in failures:
        print(f"  - {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
