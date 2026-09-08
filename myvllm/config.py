from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from transformers import AutoConfig

from myvllm.preflight import run_preflight
from myvllm.quant.compressed_tensors import inspect_quant_artifact

if TYPE_CHECKING:
    from myvllm.quant.compressed_tensors import QuantArtifactMetadata


@dataclass(slots=True)
class Config:
    """引擎启动配置；跨模块执行路径由 preflight 统一解析。"""

    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1

    # None=auto；False 使用 CUDA graph。
    enforce_eager: bool | None = None
    hf_config: AutoConfig | None = None
    eos: int = -1

    # KV cache。
    kvcache_block_size: int = 16
    kvcache_dtype: str = "fp16"
    num_kvcache_blocks: int = -1

    # Operator backend。
    operator_backend: str = "cutlass"
    attention_backend: str | None = None
    decode_qkv_preprocess_backend: str = "auto"

    # Qwen3.5 GDN backends。
    gdn_decode_frontend_backend: str = "auto"
    gdn_decode_core_backend: str = "auto"
    gdn_prefill_conv_backend: str = "fla"

    # Active KV eviction 默认关闭
    kv_eviction_min_retained_tokens: int | None = None
    kv_eviction_high_watermark: float = 0.95
    kv_eviction_low_watermark: float = 0.90
    kv_eviction_preemption_window: int = 32
    kv_eviction_preemption_threshold: int = 2
    kv_eviction_recent_window: int = 32

    # Prefix Cache。默认 LRU；ARC 保留为显式可选策略。
    prefix_cache_eviction_policy: str = "lru"
    enable_prefix_cache: bool = True

    # Hybrid prefix：GPU / Host GDN checkpoints。
    hybrid_state_cache_slots: int = 8
    hybrid_state_cache_interval: int = 512
    hybrid_state_gpu_eviction_policy: str = "lru"
    hybrid_state_host_bytes: int | None = None
    hybrid_state_host_staging_slots: int = 2
    hybrid_state_host_lookup: bool = True
    hybrid_state_host_sync_restore: bool = False
    # 预填充中途检查点的取得方式。"step_end"：调度步停在检查点位置、取前向末态；
    # "in_kernel"：GDN 分块算子在块起点旁路写出 FP32 状态，合法点不再截断调度步（V4R 阶段 3）。
    hybrid_state_materialization: str = "step_end"

    # Preemption recovery / hybrid swap。
    preemption_recovery: str = "auto"
    hybrid_swap_max_checkpoints: int = 1
    hybrid_swap_overflow: str = "recompute"
    hybrid_swap_chunk_bytes: int = 16 * 2**20
    hybrid_swap_host_bytes: int | None = None

    # Weight / activation quantization。
    quantization: str | None = None
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(init=False, default=None, repr=False)
    w8a8_producer_fusion: bool = True
    w8a8_int8_producer_backend: str | None = None
    w8a8_fp8_producer_backend: str | None = None
    w8a8_int8_gemm_backend: str | None = None
    w8a8_fp8_gemm_backend: str | None = None

    # Speculative decoding。
    speculative: bool = False
    speculative_method: str = "ngram"
    eagle3_model: str | None = None
    num_speculative_tokens: int = 4

    # N-gram draft。
    ngram_max: int = 3
    ngram_min: int = 2
    ngram_corpus_max_entries: int = 65536

    # EAGLE-3 draft KV。
    eagle3_draft_kv_max_tokens: int | None = None

    def __post_init__(self) -> None:
        run_preflight(
            self,
            auto_config_loader=AutoConfig.from_pretrained,
            artifact_inspector=inspect_quant_artifact,
        )
