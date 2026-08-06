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
    # 量化 KV（INT8/FP8）下 prefill 的 attention 消费端。"native"：与 attention_backend 同一套
    # kernel。"flash_attn"：新鲜 prefill 把原精度 K/V 交给 flash-attn；prefix 命中 / 分块 prefill
    # 先把引用到的 8-bit 页反量化成模型 dtype 的 256-token 临时页，再走 flash-attn 分页 prefill。
    # KV 写入、decode 与 cache 布局不变，仅支持 attention_backend='cuda'。
    # "auto"：量化 KV + attention_backend='cuda' + block 与 256 可对齐 + 已装 flash-attn 时解析为
    # "flash_attn"，否则为 "native"（原精度 KV 恒为 native）。
    quantized_prefill_backend: str = "auto"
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
    # GPU 检查点池默认 73 槽：Qwen3.5 8-bit（INT8 / FP8 同字节数）检查点每槽 14,548,992 B，约 1 GiB。9B / RTX 5090 的 Mooncake
    # Tool&Agent 回放中，73 槽单靠 GPU 只缺约 3% 可复用快照，CPU 层补齐后与 8 槽 + CPU 的复用相同；
    # 再往上加槽只占显存、挤掉 KV。只开前缀缓存时才分配。
    hybrid_state_cache_slots: int = 73
    hybrid_state_cache_interval: int = 512
    hybrid_state_gpu_eviction_policy: str = "lru"
    hybrid_state_host_bytes: int | None = None
    hybrid_state_host_staging_slots: int = 2
    hybrid_state_host_lookup: bool = True
    hybrid_state_host_sync_restore: bool = False
    # 预填充中途检查点的取得方式。"step_end"：调度步停在检查点位置、取前向末态；
    # "in_kernel"：GDN 分块算子在块起点旁路写出状态（8-bit 池就地量化），合法点不再截断调度步。
    # None（auto）：Qwen3.5、开启前缀缓存且 max_num_batched_tokens >= 64 时解析为 "in_kernel"，
    # 否则为 "step_end"。
    hybrid_state_materialization: str | None = None
    # GPU 检查点池与 host 层共用的递归状态格式。"fp8" / "int8"：E4M3FN / int8 负载 + 每（层，头，v）
    # 一个 FP32 缩放因子，每份约 13.9 MiB（FP32 为 49.5 MiB），8 槽 FP32 的显存约可放 28 槽 8-bit；卷积状态与
    # 活动池不变。8-bit 下前缀命中与不命中的输出可以不同；需要逐 token 一致时显式设 "fp32"。
    # in_kernel 导出点由分块 kernel 旁路就地量化，与步末保存同一格式。与 8-bit 活动态同时使用时两者必须同格式。
    # None（auto）：Qwen3.5 且开启前缀缓存时解析为 "fp8"（活动态显式为 "int8" 时跟随为 "int8"），
    # 否则为 "fp32"。
    hybrid_state_checkpoint_dtype: str | None = None
    # GDN 活动递归状态（每条运行中序列一份，decode 每步整份读写）的存储格式。"fp32"：原样。
    # "fp8" / "int8"：与同格式检查点同一字段表与量化公式（每（层，头，v）列沿 K 取 absmax），
    # decode core 每步反量化 → 更新 → 重新量化写回，读写字节约为 FP32 的 1/4；卷积状态不变。与同格式检查点
    # 同时使用时保存 / 恢复都是逐字段拷贝，前缀命中与不命中的状态逐位一致；不能与另一种 8-bit 检查点混用。
    # 8-bit 格式仅 Qwen3.5。None（auto）：Qwen3.5 解析为 "fp8"（检查点显式为 "int8" 时跟随为 "int8"），
    # 否则为 "fp32"。
    hybrid_state_active_dtype: str | None = None

    # Preemption recovery / hybrid swap。
    preemption_recovery: str = "auto"
    # 同时持有的换出 checkpoint 份数上限。None（auto）：按 host 页池几何推导，使容量只由
    # hybrid_swap_host_bytes 决定、lease 不会先于页耗尽；显式整数供对照与回归。
    hybrid_swap_max_checkpoints: int | None = None
    hybrid_swap_overflow: str = "recompute"
    # 抢占水位（两种恢复方式都生效）：准入与换回要给每个活动请求留出再长一块的余量（高水位），
    # hybrid_swap 下按下一步的确定需求提前一步换出（低水位）。False 时与旧行为逐位一致，供对照。
    preemption_watermark: bool = True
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

    # 投机解码。当前只支持 Qwen3.5 自带的 MTP 层做 draft：``mtp_model`` 指向
    # ``myvllm/quant/mtp_artifact.py`` 抽出的 BF16 ``mtp.*`` 产物目录。
    speculative_method: str | None = None
    num_speculative_tokens: int = 3
    mtp_model: str | None = None
    # draft 只在这个高频 token 子集上取 argmax（``myvllm/quant/mtp_draft_vocab.py`` 产出的 JSON）；
    # 验证仍用整词表，只影响接受率。None 表示 draft 用整词表。
    mtp_draft_vocab: str | None = None

    def __post_init__(self) -> None:
        run_preflight(
            self,
            auto_config_loader=AutoConfig.from_pretrained,
            artifact_inspector=inspect_quant_artifact,
        )
