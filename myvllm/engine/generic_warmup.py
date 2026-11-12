"""在 KV 定容前测到通用后端的长前缀续跑与 decode 临时空间。"""

from contextlib import ExitStack

import torch

from myvllm.context import Context, GenericBatchMetadata, use_context
from myvllm.engine.kv.layout import kv_payload_dtype
from myvllm.layers.attention import Attention, KVCacheStorage
from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet


@torch.inference_mode()
def warmup_generic_paged(runner) -> int:
    cfg = runner.config
    device = next(runner.model.parameters()).device
    dtype = cfg.hf_config.dtype
    bs, n = runner.block_size, cfg.max_model_len
    # 留一个历史 token，覆盖右对齐 causal mask；按最大可见长度实际 gather，而非只测 fresh。
    suffix = max(1, min(cfg.max_num_batched_tokens, n - 1))
    tail_pages = (n - 1) // bs - (n - suffix) // bs + 1
    payload_dtype = kv_payload_dtype(cfg.kvcache_dtype, dtype)

    with ExitStack() as cleanup:
        def bind(layer, name, value):
            cleanup.callback(setattr, layer, name, getattr(layer, name))
            setattr(layer, name, value)

        for layer in runner.model.modules():
            if isinstance(layer, Attention):
                # 完整历史页只读，均映射到零页；本步触及的页独立，以保留真实 scatter/gather 语义。
                shape = (1 + tail_pages, bs, layer.num_kv_heads, layer.head_dim)
                k, v = torch.zeros((2, *shape), dtype=payload_dtype, device=device)
                ks, vs = (torch.ones((2, *shape[:-1]), dtype=torch.float32, device=device)
                          if payload_dtype == torch.float8_e4m3fn else (None, None))
                bind(layer, 'kv_storage', KVCacheStorage(k, v, ks, vs))
            elif isinstance(layer, Qwen3_5GatedDeltaNet):
                bind(layer, 'conv_state_cache', torch.ones((1, layer.conv_dim, layer.conv_kernel_size),
                                                          dtype=dtype, device=device))
                bind(layer, 'recurrent_state_cache', torch.full((1, layer.num_value_heads, layer.value_head_dim,
                                                                layer.key_head_dim), 0.01, dtype=torch.bfloat16,
                                                               device=device))

        # 正式运行也有 KV/GDN 池，只预留其上叠加的前向临时空间。
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        for count, decode in ((suffix, False), (1, True)):
            prefix_pages = (n - count) // bs
            writable = (n - 1) // bs + 1 - prefix_pages
            table = [0] * prefix_pages + list(range(1, writable + 1))
            positions = torch.arange(n - count, n, device=device)
            pages = torch.tensor([table], device=device, dtype=torch.int32)
            context = Context(
                is_prefill=not decode, query_lengths=(count,),
                generic_batch=GenericBatchMetadata((0, count), (n,), (0,)),
                cu_seqlens_q=torch.tensor([0, count], dtype=torch.int32, device=device),
                cu_seqlens_k=torch.tensor([0, n], dtype=torch.int32, device=device),
                context_lens=torch.tensor([n], device=device, dtype=torch.int32) if decode else None,
                max_seqlen_q=count, max_seqlen_k=n, block_tables=pages,
                slot_mapping=(pages[0, positions // bs] * bs + positions % bs).int(),
                attention_plan=runner._prepare_attention([count], [n], [table], decode=decode),
            )
            with use_context(context):
                runner.model.compute_logits(runner.model(torch.zeros_like(positions), positions))
        return torch.cuda.max_memory_allocated(device) - baseline
