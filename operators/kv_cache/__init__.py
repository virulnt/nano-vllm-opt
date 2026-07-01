"""FP16/BF16、INT8 与 FP8 分页 KV cache 的 store/dequant operator family。

8-bit 路径共用的是**存储契约**：signed `torch.int8` 或 `torch.float8_e4m3fn` payload
与 per-token-per-KV-head 的 FP32 缩放页按同一层、同一物理块索引绑定，没有零点；
分配、共享、复用、回收全程同生命周期（不变式细节见 `.claude/rules/kv-cache.md`）。
两档数学不同，不合并成一句「对称整数量化」：INT8 是对称均匀整数量化，绝对分辨率
`absmax/127`；FP8 是缩放后的 E4M3FN 浮点表示，相对精度约 `2^-4`，无 Inf 编码，
转换前必须显式钳位。实测量化误差按 kind 反向：FP8 相对对称 INT8 的误差在 K 上仅
1.19×（部分重尾层反超 INT8），只在 V 上一致地差（3.70×，前置 spec §2.3）——精度
结论必须分 K/V 下，不得合并成一个比值。这些生命周期语义
不属于本次迁移范围，本 family 只负责 store/gather/dequant 的 kernel 实现位置，
不改 block manager、scheduler 或引用计数（迁移 spec §2.3、§4）。

三个 backend 的分工：

* ``pytorch``：INT8 的完整量化/scatter/gather/attention correctness oracle，另有 FP8
  写入 oracle（FP8 payload 只按 ULP 界限对拍，不能声称逐位相等）。
* ``triton``：默认生产实现——``store_fp16``（原精度 scatter）、
  ``store_per_token_head``（融合 INT8/FP8 量化 + scatter，含 `PagedEviction` 依赖的
  ``score_sum`` 旁挂统计）、``materialize_quantized``（"乙档"评测对照，不进生产推理路径）。
* ``cuda``：``store_fp16`` 与原生 FP16/BF16 attention、``store_int8``（含
  ``score_sum``）与原生 INT8 decode，以及 ``store_fp8`` 与 correctness-first FP8 decode
  都在显式 ``attention_backend="cuda"`` 下可达；INT8/FP8 decode 都有 split-K，量化分页
  prefill 也走 correctness-first CUDA kernel。``materialize_quantized`` 仅是"乙档"评测
  对照，不接生产 attention。

惰性导入子模块（PEP 562），理由同 `operators.gemm`：CPU-only 环境下
``import operators.kv_cache`` 不应触发 Triton 编译或 CUDA extension 构建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from operators._registry import Entry, OperatorSpec, lazy_submodule_getattr

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

SPEC = OperatorSpec(
    backends={
        "pytorch": {
            "quantize_symmetric_int8": Entry("oracle", "对称 INT8 量化参考"),
            "dequantize_symmetric_int8": Entry("oracle", "对称 INT8 反量化参考"),
            "scatter_int8_reference": Entry("oracle", "分页 scatter 参考"),
            "quantize_symmetric_fp8": Entry("oracle", "FP8 量化参考，按 ULP 界限对拍"),
            "dequantize_symmetric_fp8": Entry("oracle", "FP8 反量化参考"),
            "scatter_fp8_reference": Entry("oracle", "FP8 分页 scatter 参考"),
            "gather_paged_int8_reference": Entry("oracle", "分页 gather 参考"),
            "paged_attention_int8_reference": Entry("oracle", "INT8 分页 decode 参考"),
            "paged_prefill_attention_int8_reference": Entry("oracle", "INT8 分页 prefill 参考"),
        },
        "triton": {
            "store_kvcache": Entry("production", "原精度 scatter"),
            "quantize_and_scatter_int8": Entry("production", "融合 INT8 量化 + scatter"),
            "quantize_and_scatter_per_token_head": Entry(
                "production", "融合 INT8/FP8 量化 + scatter，含 PagedEviction 依赖的 score_sum"
            ),
            "materialize_paged_quantized_kv": Entry(
                "eval", "「乙档」评测对照，不进生产推理路径"
            ),
        },
        "cuda": {
            "materialize_quantized": Entry("eval", "量化 KV 乙档物化基线，不接生产 attention"),
            "store_fp16": Entry(
                "production", "attention_backend=\"cuda\" 的原精度分页 scatter"
            ),
            "store_fp8": Entry(
                "production", "attention_backend=\"cuda\" 的 E4M3FN scatter；对应单核 decode"
            ),
            "store_int8": Entry(
                "production", "attention_backend=\"cuda\" 时经 kv_backend.py 调用；含 score_sum"
            ),
        },
    },
    unsupported={
        "cutlass": "不适合：本族是量化 + scatter/gather，无 GEMM 主循环",
        "cute": "不适合：同上",
    },
)

__all__ = ["pytorch", "triton", "cuda", "SPEC"]

__getattr__ = lazy_submodule_getattr(__name__, SPEC)


def __dir__() -> list[str]:
    return sorted(__all__)
