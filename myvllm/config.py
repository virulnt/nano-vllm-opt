from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from transformers import AutoConfig

if TYPE_CHECKING:
    from quant.compressed_tensors import QuantArtifactMetadata


DEFAULT_NUM_SPECULATIVE_TOKENS = 4

# 离线 W8A8 导出；校准参数仅用于 GPTQ。
DEFAULT_QUANT_METHOD = "rtn"
DEFAULT_CALIB_SAMPLES = 512
DEFAULT_CALIB_SEQLEN = 1024
DEFAULT_CALIB_SEED = 0


def normalize_kvcache_dtype(name: str) -> str:
    if name in ("bf16", "fp16"):
        return "bf16"
    if name in ("fp8", "fp8_per_token_head"):
        return "fp8"
    raise ValueError(f"未知 kvcache_dtype: {name!r}，只支持 'bf16' 或 'fp8'")


@dataclass(slots=True)
class Config:
    """引擎启动配置；hf_config 从模型目录加载，eos 由 tokenizer 设置，均非构造参数。"""

    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1

    # None=auto；False 使用 CUDA graph。
    enforce_eager: bool | None = None
    execution_backend: str = "auto"
    flashinfer_attention: bool = field(init=False, default=True)
    flashinfer_gdn: bool = field(init=False, default=True)
    hf_config: AutoConfig = field(init=False)
    eos: int = field(init=False, default=-1)

    # bf16 使用模型原精度，fp8 按 (token, kv_head) 单独保存 FP32 scale。
    kvcache_block_size: int = 16
    kvcache_dtype: str = "bf16"
    num_kvcache_blocks: int = -1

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
    # GPU / CPU 前缀快照与 swap 跟随递归活动态；卷积状态仍按模型 dtype。
    gdn_state_dtype: str = "bf16"

    # Preemption recovery / hybrid swap。
    preemption_recovery: str = "auto"
    # 同时持有的换出 checkpoint 份数上限。None（auto）：按 host 页池几何推导，使容量只由
    # hybrid_swap_host_bytes 决定、lease 不会先于页耗尽；显式整数供对照与回归。
    hybrid_swap_max_checkpoints: int | None = None
    hybrid_swap_overflow: str = "recompute"
    # 抢占水位默认关闭。开启时，准入与换回按剩余生成配额预留至多一块增长余量（高水位），
    # hybrid_swap 下按下一步的确定需求提前一步换出（低水位）。False 只关闭水位策略，基础页与恢复尾页的保护仍生效。
    preemption_watermark: bool = False
    # 仅 hybrid_swap 换回的增长预留视野；None 保持一整块，显式 0..block_size 用于受控对照。
    # 不改变新请求准入或主动换出；0 仍预留本步欠的尾页，不保证恢复后免于再次抢占。
    hybrid_swap_restore_headroom_tokens: int | None = None
    # Experimental: only wait for D2H when its pages can admit blocked decode rows.
    hybrid_swap_wait_for_decode_pages: bool = False
    hybrid_swap_chunk_bytes: int = 16 * 2**20
    hybrid_swap_host_bytes: int | None = None

    # None 自动检测 checkpoint，w8a8_fp8 要求已离线量化的 compressed-tensors 权重。
    quantization: str | None = None
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(init=False, default=None, repr=False)
    w8a8_producer_fusion: bool = True

    # 投机解码。当前只支持 Qwen3.5 自带的 MTP 层做 draft：``mtp_model`` 指向
    # ``myvllm/models/mtp_weights.py`` 抽出的 BF16 ``mtp.*`` 产物目录。
    speculative_method: str | None = None
    num_speculative_tokens: int = DEFAULT_NUM_SPECULATIVE_TOKENS
    mtp_model: str | None = None
    # Cross-page proposals can change greedy output on SM120; diagnostic use only.
    mtp_reserve_proposal_pages: bool = False
    mtp_causal_row_attention: bool = False
    mtp_draft_cuda_graph: bool = False
    # 仅保留 FP8 配置值，用于显式配置与 benchmark 记录；不改变 Target Head 精度。
    mtp_draft_head_quantization: str = "fp8"
    # MTP 由 BF16 CuTe Target Verify 限定为 SM120；FP8 Draft Head 默认选 cute_fused。
    mtp_draft_head_backend: str = "auto"
    # draft 只在这个高频 token 子集上取 argmax（``myvllm/models/mtp_vocab.py`` 产出的 JSON）；
    # 验证仍用整词表，只影响接受率。None 表示 draft 用整词表。
    mtp_draft_vocab: str | None = None
    mtp_draft_vocab_ids: tuple[int, ...] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        from myvllm.preflight import run_preflight

        run_preflight(self)


@dataclass(slots=True)
class SamplingParams:
    """生成采样参数；temperature=0 表示 greedy，取值越界时抛 ValueError。"""

    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0

    def __post_init__(self):
        if not self.temperature >= 0:
            raise ValueError("temperature must be non-negative (0 = greedy)")
        if not self.max_tokens >= 1:
            raise ValueError("max_tokens must be >= 1")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not self.top_k >= 0:
            raise ValueError("top_k must be >= 0 (0 = disabled)")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if not -2 <= self.presence_penalty <= 2:
            raise ValueError("presence_penalty must be in [-2, 2]")
