import torch
from torch import nn
import triton
import triton.language as tl

from myvllm.kernels.triton_attn import paged_decode_triton
from myvllm.kernels.triton_prefill import paged_prefill_triton, varlen_prefill_triton
from myvllm.utils.context import get_context

# attention 后端开关（全链路：prefill + decode），由 ModelRunner 依据
# Config.attention_backend 设置。
# 用模块级全局而非构造参数，避免把 config 穿透到每个模型的 Attention 构造处。
_ATTENTION_BACKEND = "triton"


def set_attention_backend(backend: str):
    global _ATTENTION_BACKEND
    assert backend in ("flash_attn", "triton")
    _ATTENTION_BACKEND = backend


def _import_flash_attn():
    """延迟 import：flash-attn 仅作对比基线后端，默认 triton 后端无需安装。"""
    try:
        import flash_attn
    except ImportError as e:
        raise ImportError(
            "attention_backend='flash_attn' 需要 flash-attn 库（仅用于对比基线），"
            "默认 triton 后端无需安装"
        ) from e
    return flash_attn


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # [N，num_kv_head, head_dim] , N 为所有用户拼再一块的token 数量， 拒绝padding, flat(3 + 4 + 5)
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if _ATTENTION_BACKEND == "triton":
                if context.block_tables is not None:    # prefix cache：K/V 全量在分页 cache
                    o = paged_prefill_triton(q, k_cache, v_cache, context.block_tables,
                                             context.cu_seqlens_q, context.cu_seqlens_k,
                                             context.max_seqlen_q, scale=self.scale)
                else:
                    #   prompt tokens  -->  Q,K,V 线性投影  -->  store_kvcache 写入
                    #                     -->  flash_attn_varlen（整段或带 prefix 的 cache）
                    o = varlen_prefill_triton(q, k, v,
                                              context.cu_seqlens_q, context.cu_seqlens_k,
                                              context.max_seqlen_q, scale=self.scale)
            else:
                if context.block_tables is not None:    # prefix cache
                    k, v = k_cache, v_cache
                o = _import_flash_attn().flash_attn_varlen_func(
                    q, k, v,
                    max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                    max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                    softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            if _ATTENTION_BACKEND == "triton":
                # 自研分页 kernel：q/输出为 (batch, num_heads, head_dim)，
                # 无 host 同步，可被 CUDA graph 捕获
                o = paged_decode_triton(q, k_cache, v_cache,
                                        context.block_tables, context.context_lens,
                                        scale=self.scale)
            else:
                #   1 new token      -->  Q ；K,V 新向量写入 cache
                #                     -->  flash_attn_with_kvcache（读大块 cache）
                o = _import_flash_attn().flash_attn_with_kvcache(
                    q.unsqueeze(1), k_cache, v_cache,
                    cache_seqlens=context.context_lens, block_table=context.block_tables,
                    softmax_scale=self.scale, causal=True)
        return o
