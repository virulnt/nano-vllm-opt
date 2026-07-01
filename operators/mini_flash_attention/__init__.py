"""mini_flash_attention operator family：同一语义的三个独立实现。

三个 backend 是**平级实现**，不是主实现加降级链。`attention_backend="cuda"` 显式
选择原生 FP16/BF16 路径或量化 decode；其中 FP8 decode 是 correctness-first 单核/split-K，
不暗示性能结论。本模块只暴露 backend 命名空间，不提供"自动选最快后端"的入口：调用方
显式选择，选错时在对应 wrapper 处报错。生产引擎默认接 `triton`，`attention_backend="cuda"`
时改走 `cuda`（见 `myvllm/engine/kv_backend.py`）。

能力矩阵（第一阶段）：

===========================  ========  =========================  ===================
能力                         pytorch   triton                     cuda
===========================  ========  =========================  ===================
dense prefill                oracle    经 varlen                  支持
varlen causal prefill        oracle    支持                       支持
paged FP16/BF16 prefill      oracle    支持                       支持（page 16/32/64/256）
dense decode                 oracle    单核 + split-K             支持
paged FP16/BF16 decode       oracle    单核 + split-K             支持
paged INT8/FP8 KV            oracle    支持                       INT8/FP8 prefill + decode（decode 含 split-K）
MHA / GQA                    支持      支持                       支持
自定义 softmax scale         支持      支持                       支持
head_dim                     任意      2 的幂                     仅 64 / 128
===========================  ========  =========================  ===================

CUDA backend 的量化能力：INT8 走 `paged_decode_quantized_cuda_auto`，FP8 走
`paged_decode_quantized_fp8_cuda_auto`；两档都有 split-K + 同一 LSE merge 数学，但 FP8
实现仍是 correctness-first，未作性能结论。两档量化分页 prefill 也是 correctness-first
CUDA 实现，未作性能结论。传入 uint8 等 dtype 不匹配的 payload 会在 dtype 检查处显式
报错，不会静默退回 Triton。

按 PEP 562 惰性导入子模块：只用 PyTorch oracle 的调用方不必付 Triton 的 import 代价，
CUDA extension 更是要到第一次调用 kernel 时才编译。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from operators._registry import Entry, OperatorSpec, lazy_submodule_getattr

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

SPEC = OperatorSpec(
    backends={
        "pytorch": {
            "varlen_attention_ref": Entry(
                "production", "myvllm/engine/kv_backend.py 真实调用，不只是 oracle"
            ),
            "dense_attention_ref": Entry("oracle", "dense prefill 参考"),
            "decode_attention_ref": Entry("oracle", "dense decode 参考"),
            "paged_attention_ref": Entry("oracle", "分页 prefill 参考"),
            "paged_decode_attention_ref": Entry("oracle", "分页 decode 参考"),
            "gather_paged_kv": Entry("oracle", "分页 KV 收集参考"),
            "dequantize_symmetric_kv": Entry("oracle", "量化 KV 反量化参考"),
        },
        "triton": {
            "paged_decode_triton": Entry("production", "默认分页 decode"),
            "paged_decode_quantized": Entry("production", "量化 KV 分页 decode"),
            "varlen_prefill_triton": Entry("production", "varlen causal prefill"),
            "paged_prefill_triton": Entry("production", "分页 prefill"),
            "paged_prefill_quantized_triton": Entry("production", "量化 KV 分页 prefill"),
            "flash_decode_triton": Entry("study", "dense decode 对照"),
            "paged_flash_decode_triton": Entry("study", "分页 decode 对照"),
            "triton_decode_attention": Entry("study", "单核 decode 对照"),
        },
        "cuda": {
            "paged_prefill_quantized_cuda": Entry(
                "production", "INT8/FP8 correctness-first paged prefill；经 kv_backend.py 调用"
            ),
            "paged_decode_quantized_cuda_auto": Entry(
                "production", "attention_backend=\"cuda\" 时经 kv_backend.py 调用"
            ),
            "paged_decode_quantized_cuda": Entry("study", "固定 split 数的显式入口"),
            "paged_decode_quantized_fp8_cuda_auto": Entry(
                "production", "FP8 E4M3FN 单核/split-K decode；经 kv_backend.py 显式选择"
            ),
            "flash_attn_func_cuda": Entry("study", "dense prefill 对照"),
            "flash_attn_varlen_func_cuda": Entry(
                "production", "FP16/BF16 CUDA varlen 与 paged prefill；经 kv_backend.py 调用"
            ),
            "flash_attn_with_kvcache_cuda": Entry(
                "production", "FP16/BF16 CUDA paged decode；经 kv_backend.py 调用"
            ),
        },
    },
    unsupported={
        "cutlass": "未实现",
        "cute": "未实现",
    },
)

__all__ = ["pytorch", "triton", "cuda", "SPEC"]

__getattr__ = lazy_submodule_getattr(__name__, SPEC)


def __dir__() -> list[str]:
    return sorted(__all__)
