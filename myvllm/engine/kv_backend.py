"""一次 Attention 调用内的 KV 写入与 attention 计算后端。"""

from dataclasses import dataclass
from typing import Protocol

import torch

from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode
from myvllm.utils.context import Context, PrefillGroup
from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    scatter_int8_reference,
)
from operators.mini_flash_attention.pytorch import varlen_attention_ref


# Triton 是显式 backend，不应在导入 CUDA/CUTLASS 主线时加载。保留模块级 wrapper，既让
# dispatch 可测试，也把全部 lazy-import 边界集中在这里。
def store_kvcache(*args, **kwargs):
    from operators.kv_cache.triton import store_kvcache as impl

    return impl(*args, **kwargs)


def quantize_and_scatter_per_token_head(*args, **kwargs):
    from operators.kv_cache.triton import quantize_and_scatter_per_token_head as impl

    return impl(*args, **kwargs)


def paged_prefill_triton(*args, **kwargs):
    from operators.mini_flash_attention.triton.prefill import paged_prefill_triton as impl

    return impl(*args, **kwargs)


def varlen_prefill_triton(*args, **kwargs):
    from operators.mini_flash_attention.triton.prefill import varlen_prefill_triton as impl

    return impl(*args, **kwargs)


def paged_decode_triton(*args, **kwargs):
    from operators.mini_flash_attention.triton.decode import paged_decode_triton as impl

    return impl(*args, **kwargs)


def paged_prefill_quantized_triton(*args, **kwargs):
    from operators.mini_flash_attention.triton.prefill import (
        paged_prefill_quantized_triton as impl,
    )

    return impl(*args, **kwargs)


def paged_decode_quantized(*args, **kwargs):
    from operators.mini_flash_attention.triton.paged_decode_quantized import (
        paged_decode_quantized as impl,
    )

    return impl(*args, **kwargs)


@dataclass(slots=True)
class KVCacheStorage:
    """单层 K/V、可选缩放页和共享 token-head 驱逐分数的轻量视图。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None
    score_sum: torch.Tensor | None = None
    layer_id: int = -1


class KVCacheBackend(Protocol):
    """Attention 的 KV 写入与读取策略接口。

    ``prefill`` 和 ``decode`` 必须先把本轮 K/V 写入 ``storage``，再按
    ``metadata`` 选择 dense 或 paged 读取；返回张量保持 query 的逻辑 shape。
    """

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        """只消费已经写入的 paged cache，不触发 K/V store。"""
        ...


def _import_flash_attn():
    """延迟导入可选的 flash-attn 对照后端。"""
    try:
        import flash_attn
    except ImportError as error:
        raise ImportError(
            "attention_backend='flash_attn' 需要 flash-attn 库（仅用于对比基线），默认 triton 后端无需安装"
        ) from error
    return flash_attn


class Fp16KVBackend:
    """保持模型 dtype KV Cache 的无状态 backend。

    开启 score 驱逐时，FP16/BF16 scatter 与量化路径一样在写入前的 K/V 上更新独立
    FP32 分数页；payload 不量化不等于省略驱逐元数据。``attention_backend="cuda"``
    走原生 CUDA FP16/BF16 scatter、score、varlen/paged prefill 与 paged decode，
    不会回落 Triton。
    """

    def __init__(self, attention_backend: str = "triton"):
        if attention_backend not in ("flash_attn", "triton", "cuda"):
            raise ValueError(f"未知 attention_backend: {attention_backend!r}")
        self.attention_backend = attention_backend

    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        if not _has_storage(storage):
            return
        if self.attention_backend == "cuda":
            from operators.kv_cache.cuda import store_fp16

            store_fp16(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                score_sum=storage.score_sum,
                layer_id=storage.layer_id,
            )
            return
        store_kvcache(
            k,
            v,
            storage.k_cache,
            storage.v_cache,
            metadata.slot_mapping,
            score_sum=storage.score_sum,
            layer_id=storage.layer_id,
        )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        if self.attention_backend == "triton":
            if metadata.block_tables is not None:
                return paged_prefill_triton(
                    q,
                    storage.k_cache,
                    storage.v_cache,
                    metadata.block_tables,
                    metadata.cu_seqlens_q,
                    metadata.cu_seqlens_k,
                    metadata.max_seqlen_q,
                    scale=softmax_scale,
                )
            return varlen_prefill_triton(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                scale=softmax_scale,
            )
        if self.attention_backend == "cuda":
            from operators.mini_flash_attention.cuda import flash_attn_varlen_func_cuda

            if metadata.block_tables is not None:
                k, v = storage.k_cache, storage.v_cache
            return flash_attn_varlen_func_cuda(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                metadata.max_seqlen_k,
                causal=True,
                softmax_scale=softmax_scale,
                block_table=metadata.block_tables,
            )

        if metadata.block_tables is not None:
            k, v = storage.k_cache, storage.v_cache
        return _import_flash_attn().flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=metadata.max_seqlen_q,
            cu_seqlens_q=metadata.cu_seqlens_q,
            max_seqlen_k=metadata.max_seqlen_k,
            cu_seqlens_k=metadata.cu_seqlens_k,
            softmax_scale=softmax_scale,
            causal=True,
            block_table=metadata.block_tables,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        return self.decode_cached(q, storage, metadata, softmax_scale)

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        if self.attention_backend == "triton":
            return paged_decode_triton(
                q,
                storage.k_cache,
                storage.v_cache,
                metadata.block_tables,
                metadata.context_lens,
                scale=softmax_scale,
            )
        if self.attention_backend == "cuda":
            from operators.mini_flash_attention.cuda import flash_attn_with_kvcache_cuda

            return flash_attn_with_kvcache_cuda(
                q.unsqueeze(1),
                storage.k_cache,
                storage.v_cache,
                seqlens_k=metadata.context_lens,
                block_table=metadata.block_tables,
                causal=False,
                softmax_scale=softmax_scale,
            ).squeeze(1)
        return _import_flash_attn().flash_attn_with_kvcache(
            q.unsqueeze(1),
            storage.k_cache,
            storage.v_cache,
            cache_seqlens=metadata.context_lens,
            block_table=metadata.block_tables,
            softmax_scale=softmax_scale,
            causal=True,
        )


def _has_storage(storage: KVCacheStorage) -> bool:
    return bool(storage.k_cache.numel() and storage.v_cache.numel())


def _require_decode_metadata(metadata: Context) -> None:
    if getattr(metadata, "is_prefill", False):
        raise RuntimeError("decode_cached 只允许 decode metadata")


def _validated_prefill_groups(metadata: Context, num_query_rows: int) -> tuple[PrefillGroup, ...] | None:
    """校验 mixed-prefill 分段完整覆盖 query，避免部分行静默漏算。"""
    groups = getattr(metadata, "prefill_groups", None)
    if not groups:
        return None
    expected_start = 0
    for group in groups:
        if group.query_start != expected_start or group.query_end <= group.query_start:
            raise ValueError(
                "prefill_groups 必须按顺序无空洞覆盖 query："
                f"期望 start={expected_start}，实际 "
                f"[{group.query_start}, {group.query_end})"
            )
        expected_start = group.query_end
    if expected_start != num_query_rows:
        raise ValueError(f"prefill_groups 只覆盖 {expected_start}/{num_query_rows} 个 query 行")
    return groups


def _require_int8_storage(storage: KVCacheStorage, payload_dtype: torch.dtype = torch.int8) -> None:
    if not _has_storage(storage):
        return
    if storage.k_cache.dtype != payload_dtype or storage.v_cache.dtype != payload_dtype:
        raise TypeError(f"8-bit backend 要求 K/V payload 为 {payload_dtype}")
    if storage.k_scale_cache is None or storage.v_scale_cache is None:
        raise ValueError("8-bit backend 要求 K/V 缩放页")
    expected_shape = tuple(storage.k_cache.shape[:-1])
    if tuple(storage.k_scale_cache.shape) != expected_shape or tuple(storage.v_scale_cache.shape) != expected_shape:
        raise ValueError("8-bit backend 要求缩放页 shape 为 payload.shape[:-1]")
    if storage.k_scale_cache.dtype != torch.float32 or storage.v_scale_cache.dtype != torch.float32:
        raise TypeError("8-bit backend 要求 K/V 缩放页为 float32")


class TorchReferenceKVBackend:
    """纯 PyTorch INT8 路径，作为融合 kernel 的长期 correctness oracle。"""

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage)
        if _has_storage(storage):
            scatter_int8_reference(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                score_sum=storage.score_sum,
                layer_id=storage.layer_id,
            )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        groups = _validated_prefill_groups(metadata, q.size(0))
        self._store(k, v, storage, metadata)
        if groups is None:
            return self._prefill_attention(q, k, v, storage, metadata, softmax_scale)
        return torch.cat(
            [
                self._prefill_attention(
                    q[group.query_start : group.query_end],
                    k[group.query_start : group.query_end],
                    v[group.query_start : group.query_end],
                    storage,
                    group,
                    softmax_scale,
                )
                for group in groups
            ],
            dim=0,
        )

    @staticmethod
    def _prefill_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        if metadata.block_tables is None:
            return varlen_attention_ref(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                scale=softmax_scale,
            )
        return paged_prefill_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            scale=softmax_scale,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        return self.decode_cached(q, storage, metadata, softmax_scale)

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        _require_int8_storage(storage)
        return paged_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
        )


class QuantizedKVBackend:
    """融合写入、普通高精度 prefill 与融合 8-bit decode 的真实路径。

    格式（``mode``）与消费端实现（``attention_backend``）是两个正交字段：本类是
    两者的唯一调度骨架，`build_kv_backend` 按 `(mode, attention_backend)` 组合
    实例化，不可实现的组合在那里显式报错。``attention_backend`` 接受
    ``"triton"`` 或 ``"cuda"``。CUDA 的 INT8 写入与单核/split-K decode 已接线；
    FP8 写入与单核/split-K decode 也已接入；FP8 与 INT8 decode 共享原生 CUDA warp
    协作映射，只在 payload widening 阶段分化。新鲜 prefill 有意读本轮**原精度** K/V——该不变式约束的是数值
    精度而非执行后端，因此与分页分支一样按 attention_backend 派发到 varlen
    CUDA/Triton kernel；分页（decode、prefix/chunked 命中）prefill 走 consumer-fused
    CUDA/Triton kernel。mixed batch 由 ``Context.prefill_groups`` 在同一次 model forward
    内切成连续 run：全批只写一次 cache，fresh run 仍读取原精度 K/V，避免被批内 decode
    的 block table 粗粒度升级为量化分页回读。两处都不静默切换。跨 backend 的等价性
    判据是数值容差与端到端 token 一致，不是逐位相同（见 prefill 内注释）。
    """

    _PAYLOAD_DTYPE = {
        KVQuantMode.INT8_PER_TOKEN_HEAD: torch.int8,
        KVQuantMode.FP8_PER_TOKEN_HEAD: torch.float8_e4m3fn,
    }

    def __init__(self, mode: KVQuantMode, attention_backend: str = "triton"):
        if mode not in self._PAYLOAD_DTYPE:
            raise ValueError(f"QuantizedKVBackend 不支持的 KV 量化模式: {mode}")
        if attention_backend not in ("triton", "cuda"):
            raise ValueError(f"量化 KV 消费端只支持 triton 或 cuda，收到 {attention_backend!r}")
        self.mode = mode
        self.attention_backend = attention_backend
        self.payload_dtype = self._PAYLOAD_DTYPE[mode]

    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage, self.payload_dtype)
        if not _has_storage(storage):
            return
        if self.attention_backend == "cuda":
            if self.mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
                from operators.kv_cache.cuda import store_int8 as store_cuda
            else:
                from operators.kv_cache.cuda import store_fp8 as store_cuda

            store_cuda(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                score_sum=storage.score_sum,
                layer_id=storage.layer_id,
            )
            return
        quantize_and_scatter_per_token_head(
            k,
            v,
            metadata.slot_mapping,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            score_sum=storage.score_sum,
            layer_id=storage.layer_id,
        )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        groups = _validated_prefill_groups(metadata, q.size(0))
        self._store(k, v, storage, metadata)
        if groups is None:
            return self._prefill_attention(q, k, v, storage, metadata, softmax_scale)
        return torch.cat(
            [
                self._prefill_attention(
                    q[group.query_start : group.query_end],
                    k[group.query_start : group.query_end],
                    v[group.query_start : group.query_end],
                    storage,
                    group,
                    softmax_scale,
                )
                for group in groups
            ],
            dim=0,
        )

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        if metadata.block_tables is None:
            # fresh prefill：K/V 全新且未量化，按不变式用**原精度**计算。该不变式
            # 约束的是数值精度，不是由哪个后端执行，因此这里与分页分支一样按
            # attention_backend 显式派发，两条路径同源。
            #
            # 这曾经是"两个 backend 都走 Triton、输出逐位相同"（T8）。放宽为按
            # backend 派发是有意的设计变更：代价是跨 backend 不再逐位一致（实测
            # 最大绝对差 fp16 9.8e-4 / bf16 7.8e-3，属累加顺序差异），收益是
            # 量化 KV 路径不再强制依赖 Triton。等价性判据相应降为数值容差 +
            # 真实模型端到端 token 一致，与同族的分页 prefill 对拍口径一致。
            #
            # 新鲜 prefill 下 seqlen_k == seqlen_q（num_cached_tokens 为 0），故
            # K/V 就是本轮的 [total_k, kv_heads, head_dim]，不经 block table 寻址。
            if self.attention_backend == "cuda":
                from operators.mini_flash_attention.cuda import (
                    flash_attn_varlen_func_cuda,
                )

                return flash_attn_varlen_func_cuda(
                    q,
                    k,
                    v,
                    metadata.cu_seqlens_q,
                    metadata.cu_seqlens_k,
                    metadata.max_seqlen_q,
                    metadata.max_seqlen_k,
                    causal=True,
                    softmax_scale=softmax_scale,
                )
            return varlen_prefill_triton(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                scale=softmax_scale,
            )
        # 组内每条序列只有 1 个 query token（混批里的 decode 行）时改走 decode kernel。
        # tiled paged prefill 的一个 CTA 不管 q_len 多少都要串完整条可见 KV，实测 q_len=1
        # 时是 decode kernel 的 5 倍（247us vs 49us，RTX 4070 SUPER，16 序列 x 512 context，
        # INT8 payload）；ncu 显示瓶颈是 48KB shared memory 把占用率压到 2 block/SM 后
        # 延迟盖不住，不是某个单元打满，因此调 tile 尺寸解决不了。
        # 分组由 ModelRunner 在 host 侧切好，这里只读 host 侧字段，不引入设备同步。
        decode_context_lens = getattr(metadata, "context_lens", None)
        if decode_context_lens is not None:
            # 该分支的前提是「每条序列恰好一行 query」——decode kernel 按这个形状寻址。
            # 形状对不上时显式报错，不退回 prefill kernel：静默换路径会让这条优化在别的
            # 调用方手里变成难以察觉的性能悬崖或错误结果。
            if q.size(0) != decode_context_lens.numel():
                raise ValueError(
                    "带 context_lens 的 prefill 组必须每条序列恰好一行 query："
                    f"{q.size(0)} 行 vs {decode_context_lens.numel()} 条序列"
                )
            return self.decode_cached(q, storage, metadata, softmax_scale)

        # decode/prefix/chunked：可见 KV 位于分页量化 cache，走 consumer-fused read。
        if self.attention_backend == "cuda":
            from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda

            return paged_prefill_quantized_cuda(
                q,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                metadata.block_tables,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                softmax_scale=softmax_scale,
            )
        return paged_prefill_quantized_triton(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            metadata.max_seqlen_q,
            scale=softmax_scale,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        return self.decode_cached(q, storage, metadata, softmax_scale)

    def decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        _require_int8_storage(storage, self.payload_dtype)
        if self.attention_backend == "cuda":
            if self.mode is KVQuantMode.FP8_PER_TOKEN_HEAD:
                from operators.mini_flash_attention.cuda.kernel import (
                    paged_decode_quantized_fp8_cuda_auto,
                )

                return paged_decode_quantized_fp8_cuda_auto(
                    q,
                    storage.k_cache,
                    storage.v_cache,
                    storage.k_scale_cache,
                    storage.v_scale_cache,
                    metadata.block_tables,
                    metadata.context_lens,
                    softmax_scale=softmax_scale,
                    max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
                )
            # v1 单核 + split-K：任意 context 长度都能正确算，
            # 长上下文由 auto 路由自动切到 split-K（与 Triton 侧同一启发式）。
            # 形状不满足 v1 冻结工作点（head_dim=128/num_q_heads=32/
            # num_kv_heads=8/block_size=16）时，原生 CUDA 层的 TORCH_CHECK 会
            # 显式报错，这里不重复校验、不静默降级。
            from operators.mini_flash_attention.cuda.kernel import (
                paged_decode_quantized_cuda_auto,
            )

            return paged_decode_quantized_cuda_auto(
                q,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                metadata.block_tables,
                metadata.context_lens,
                softmax_scale=softmax_scale,
                max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
            )
        return paged_decode_quantized(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
            max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
        )


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "triton",
) -> KVCacheBackend:
    """根据配置构造无状态 backend。完整能力矩阵见 `QuantizedKVBackend` 类 docstring；
    这里只负责按 `(mode, attention_backend)` 派发，不可实现的组合显式报错，
    不静默回落到其它组合。
    """
    mode = get_kv_quant_mode(kvcache_dtype)
    if mode is KVQuantMode.NONE:
        if attention_backend == "triton":
            return _FP16_TRITON_BACKEND
        if attention_backend == "flash_attn":
            return _FP16_FLASH_BACKEND
        if attention_backend == "cuda":
            return _FP16_CUDA_BACKEND
        raise ValueError(f"未知 attention_backend: {attention_backend!r}")
    if mode in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        if attention_backend == "triton":
            return _QUANTIZED_TRITON_BACKENDS[mode]
        if attention_backend == "cuda":
            return _QUANTIZED_CUDA_BACKENDS[mode]
        raise ValueError("8-bit KV Cache 不支持 flash_attn attention backend")
    raise AssertionError(f"未处理的 KV 量化模式: {mode}")


_FP16_TRITON_BACKEND = Fp16KVBackend("triton")
_FP16_FLASH_BACKEND = Fp16KVBackend("flash_attn")
_FP16_CUDA_BACKEND = Fp16KVBackend("cuda")
_QUANTIZED_TRITON_BACKENDS: dict[KVQuantMode, QuantizedKVBackend] = {
    KVQuantMode.INT8_PER_TOKEN_HEAD: QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton"),
    KVQuantMode.FP8_PER_TOKEN_HEAD: QuantizedKVBackend(KVQuantMode.FP8_PER_TOKEN_HEAD, "triton"),
}
_QUANTIZED_CUDA_BACKENDS: dict[KVQuantMode, QuantizedKVBackend] = {
    KVQuantMode.INT8_PER_TOKEN_HEAD: QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda"),
    KVQuantMode.FP8_PER_TOKEN_HEAD: QuantizedKVBackend(KVQuantMode.FP8_PER_TOKEN_HEAD, "cuda"),
}
_KV_BACKEND: KVCacheBackend = _FP16_TRITON_BACKEND


def set_kv_backend(backend: KVCacheBackend) -> None:
    """设置当前进程所有 Attention 模块共享的 KV backend。"""
    global _KV_BACKEND
    _KV_BACKEND = backend


def get_kv_backend() -> KVCacheBackend:
    """返回当前进程所有 Attention 层共享的 KV backend。"""
    return _KV_BACKEND


def set_attention_backend(attention_backend: str) -> None:
    """兼容旧入口：为 FP16 KV 路径切换 attention 实现。"""
    set_kv_backend(build_kv_backend("fp16", attention_backend))
