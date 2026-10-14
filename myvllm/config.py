from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from transformers import AutoConfig

from myvllm.preflight import run_preflight
from myvllm.quant.compressed_tensors import inspect_quant_artifact

if TYPE_CHECKING:
    from myvllm.quant.compressed_tensors import QuantArtifactMetadata


DEFAULT_NUM_SPECULATIVE_TOKENS = 4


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
    # 仅选择量化 KV 的 prefill 消费端，不改变写入、decode 或布局。只剩 FlashInfer（新鲜 prefill 读原精度
    # K/V，分页 prefill 直读 FP8 payload 与 per-(token, head) scale）；auto 解析为 flashinfer。
    quantized_prefill_backend: str = "auto"
    # decode 步 attention 的 Q/K norm + RoPE：cuda 为单 kernel 融合（仅 Qwen3.5），unfused 走模型 torch 算子；
    # auto 在 Qwen3.5 上解析为 cuda。
    decode_qkv_preprocess_backend: str = "auto"
    # auto 在兼容的 BF16 Qwen3.5 上选 CuTe；Q/K 不覆盖已绑定的普通 Decode CUDA 路径。
    qwen35_qk_norm_rope_backend: str = "auto"
    qwen35_final_rmsnorm_backend: str = "auto"

    # Qwen3.5 GDN backends。解码只有 CUDA 实现（auto 解析为 cuda，不支持即报错）；
    # 预填充分块递归只有 FlashInfer，短卷积默认自研 CUDA，torch 仅作参考路径。
    gdn_decode_frontend_backend: str = "auto"
    gdn_decode_core_backend: str = "auto"
    gdn_prefill_conv_backend: str = "cuda"
    gdn_prefill_core_backend: str = "flashinfer"
    gdn_prefill_gate_backend: str = "auto"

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

    # GDN 前缀检查点：仅开启前缀缓存时分配；GPU 槽位与 KV 共用显存预算。
    hybrid_state_cache_slots: int = 73
    hybrid_state_cache_interval: int = 512
    hybrid_state_gpu_eviction_policy: str = "lru"
    hybrid_state_host_bytes: int | None = None
    hybrid_state_host_staging_slots: int = 2
    hybrid_state_host_lookup: bool = True
    hybrid_state_host_sync_restore: bool = False
    # step_end 停步取末态；in_kernel 在 GDN 块起点导出，合法点不截断调度步。
    # None：Qwen3.5 + 前缀缓存 + token 预算 >= 64 时选 in_kernel，否则选 step_end。
    hybrid_state_materialization: str | None = None
    # GPU / CPU 检查点共用格式，卷积状态不变；8-bit 递归状态按（层，头，v）存 FP32 scale。
    # in_kernel 与步末保存同格式；浮点活动态转 8-bit 检查点会引入量化误差。
    # None：Qwen3.5 + 前缀缓存沿用活动态格式，否则选 fp32。
    hybrid_state_checkpoint_dtype: str | None = None
    # 活动递归状态支持 fp32 / bf16 / fp8，卷积状态不变。BF16 每个 decode 位置写回时舍入；
    # FP8 每步解码并按列重量化。swap 同格式逐字段复制，不经过前缀检查点格式。
    # None：Qwen3.5 选 bf16，否则选 fp32。
    hybrid_state_active_dtype: str | None = None

    # Preemption recovery / hybrid swap。
    preemption_recovery: str = "auto"
    # 同时持有的换出 checkpoint 份数上限。None（auto）：按 host 页池几何推导，使容量只由
    # hybrid_swap_host_bytes 决定、lease 不会先于页耗尽；显式整数供对照与回归。
    hybrid_swap_max_checkpoints: int | None = None
    hybrid_swap_overflow: str = "recompute"
    # 抢占水位（两种恢复方式都生效）：默认准入与换回给每个活动请求留出再长一块的余量（高水位），
    # hybrid_swap 下按下一步的确定需求提前一步换出（低水位）。False 时与旧行为逐位一致，供对照。
    preemption_watermark: bool = True
    # 仅 hybrid_swap 换回的增长预留视野；None 保持一整块，显式 0..block_size 用于受控对照。
    # 不改变新请求准入或主动换出；0 仍预留本步欠的尾页，不保证恢复后免于再次抢占。
    hybrid_swap_restore_headroom_tokens: int | None = None
    hybrid_swap_chunk_bytes: int = 16 * 2**20
    hybrid_swap_host_bytes: int | None = None

    # Weight / activation quantization。
    quantization: str | None = None
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(init=False, default=None, repr=False)
    w8a8_producer_fusion: bool = True
    w8a8_fp8_producer_backend: str | None = None
    # 'cute'（CuTe DSL，默认；按模型投影形状在 graph capture 前预编译）或 'cuda'（原生 CUDA）。
    # 旧取值 'cutlass'（CUTLASS 2.x extension）已删除，preflight 显式拒绝。None 由 operator_backend 解析。
    w8a8_fp8_gemm_backend: str | None = None

    # 投机解码。当前只支持 Qwen3.5 自带的 MTP 层做 draft：``mtp_model`` 指向
    # ``myvllm/quant/mtp_artifact.py`` 抽出的 BF16 ``mtp.*`` 产物目录。
    speculative_method: str | None = None
    num_speculative_tokens: int = DEFAULT_NUM_SPECULATIVE_TOKENS
    mtp_model: str | None = None
    # 仅量化 draft 输出头；'unquantized' 使用目标头原精度，验证始终不受影响。
    mtp_draft_head_quantization: str = "fp8"
    # auto 在 SM89 / SM120 的 BF16 MTP + FP8 Draft Head 上选 cute_fused，否则选 separate。
    mtp_draft_head_backend: str = "auto"
    # 启用 MTP 时 auto 为非贪心 Verify 选 CuTe；Target 分布仍由同一个 Sampler.probs 构造。
    mtp_rejection_backend: str = "auto"
    # draft 只在这个高频 token 子集上取 argmax（``myvllm/quant/mtp_draft_vocab.py`` 产出的 JSON）；
    # 验证仍用整词表，只影响接受率。None 表示 draft 用整词表。
    mtp_draft_vocab: str | None = None

    def __post_init__(self) -> None:
        run_preflight(
            self,
            auto_config_loader=AutoConfig.from_pretrained,
            artifact_inspector=inspect_quant_artifact,
        )
