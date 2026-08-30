from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from transformers import AutoConfig

from myvllm.preflight import run_preflight
from myvllm.quant.compressed_tensors import inspect_quant_artifact

if TYPE_CHECKING:
    from myvllm.quant.compressed_tensors import QuantArtifactMetadata


@dataclass(slots=True)
class Config:
    """引擎启动配置。

    ``run_preflight`` 解析跨模块字段并拒绝不支持的组合，
    使下游只接收已确定的执行路径。
    """

    model: str
    max_num_batched_tokens: int = 16384  # 单次迭代的吞吐边界
    max_num_seqs: int = 512
    max_model_len: int = 4096  # 模型的上下文极限
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    # None 为 auto：所有支持的模型都解析为 False 并启用 CUDA graph；显式 bool 优先，解析结果
    # 写回字段并记日志。Qwen3.5 hybrid decode 只回放精确 batch bucket，其他 batch eager，避免
    # padding 行改写 GDN state；host checkpoint 层与 hybrid_swap 可与 graph 共存。
    enforce_eager: bool | None = None
    hf_config: AutoConfig | None = None
    eos: int = -1  # 未设置；0 是合法 token id，不能作哨兵。
    kvcache_block_size: int = 16
    # KV payload："fp16"、"int8_per_token_head" 或 "fp8_per_token_head"。
    # 输入别名 "int8" 在 preflight 中规范化。
    kvcache_dtype: str = "fp16"
    # -1 按运行时可用显存自动推导；正数固定 KV 容量，并在超过安全自动上限时显式失败。
    num_kvcache_blocks: int = -1
    # 主开关为各算子后端提供默认值；显式子字段优先。
    # "cuda" 是 "cutlass" 的输入别名。
    operator_backend: str = "cutlass"
    attention_backend: str | None = None
    # Qwen3 decode Q/K Norm、RoPE 与量化 KV 写侧。
    # "auto" 仅按静态能力矩阵解析；显式 "cuda" 不支持时直接报错。
    decode_qkv_preprocess_backend: str = "auto"
    # Qwen3.5 GDN decode frontend（conv state 更新、SiLU、grouped QKV）。
    # "auto" 与 decode_qkv_preprocess_backend 同一策略：只按静态能力矩阵解析成 "cuda"
    # 或 "unfused"，解析结果写回字段并记日志；显式 "cuda" 不支持时直接报错。
    gdn_decode_frontend_backend: str = "auto"
    # Qwen3.5 GDN decode core（recurrent state 原地更新、Q/K norm、gate、grouped 寻址）。
    # "fla"  ：pool gather → FLA fused_recurrent → scatter，作 reference。
    # "cuda" ：按 state_slots 直接读写 pool 的 CUDA core，要求 frontend 也是 "cuda"。
    # "auto" 与 frontend 同一策略：只按静态能力矩阵解析成 "cuda" 或 "fla"，写回字段并记日志；
    # 显式 "cuda" 不支持时直接报错。
    gdn_decode_core_backend: str = "auto"
    # Qwen3.5 GDN prefill / chunked prefill / 混批的 causal conv + SiLU 前端。
    # "fla"   ：FLA `causal_conv1d`（Triton，packed cu_seqlens，initial/final state 一次进出），
    #           FP32 累加后只舍一次 BF16，对 FP64 oracle ≤ 1 BF16 步；
    # "torch" ：逐序列 gather → cat → F.conv1d → SiLU → stack 的既有路径，只作对照。
    # 两者的 conv state 逐位一致；输出因 torch 路径多一次 BF16 中间舍入而最多差 3 步。
    gdn_prefill_conv_backend: str = "fla"
    # Active KV 有损驱逐的上下文保留下限；None 表示关闭。
    kv_eviction_min_retained_tokens: int | None = None
    kv_eviction_high_watermark: float = 0.95
    kv_eviction_low_watermark: float = 0.90
    # 近期 preemption 达到阈值后才允许进入 CRITICAL。
    kv_eviction_preemption_window: int = 32
    kv_eviction_preemption_threshold: int = 2
    # 保护最近 W 个已封闭块，默认覆盖约 512 token。
    kv_eviction_recent_window: int = 32
    # Prefix Cache 空闲块的替换策略，与 active-KV 驱逐相互独立。
    # "legacy" 为 FIFO 基线，"lru" 为 recency 基线，"arc"（默认）平衡 recency/frequency。
    prefix_cache_eviction_policy: str = "arc"
    enable_prefix_cache: bool = True
    # Qwen3.5 prefix hit 依赖 GDN state 检查点，间隔须对齐封闭 KV block，
    # 才能复用其链式哈希。检查点大小与覆盖 token 数无关，故间隔独立于 block size。
    hybrid_state_cache_slots: int = 8
    hybrid_state_cache_interval: int = 4096
    # GDN prefix 检查点的 pinned-CPU 总预算；0 表示关闭。None 为 auto：Qwen3.5 text-only
    # 且 prefix cache 开启时解析为 ``HYBRID_STATE_HOST_BYTES_AUTO``
    # （2 GiB，README 表 2 的实测预算），否则 0。显式整数优先，不满足前置条件时报错。
    # 与 CUDA graph 可共存：异步传输必须排在 capture 之外（hybrid/offload.py 入口断言），
    # restore 的消费者经 compute-stream event dependency 保证可见性。
    # 它按内容哈希寻址、可被任意请求命中；与绑定被冻结请求的 ``hybrid_swap_host_bytes``
    # 是两个不互借的池，生命周期不同（LRU 淘汰 vs 请求恢复即释放），不能合并。
    hybrid_state_host_bytes: int | None = None
    # 每次 capture/restore 使用独占 GPU staging，避免异步 D2H 读取被下一步覆盖的 source。
    # 两个 slot 允许传输与下一步回收并行。
    hybrid_state_host_staging_slots: int = 2
    # 测量对照：仍 capture，但 lookup 不可见，用来分离 write-through 成本。
    hybrid_state_host_lookup: bool = True
    # 测量对照：命中时同步等待 H2D；生产路径通过 event 异步排序。
    hybrid_state_host_sync_restore: bool = False
    # Request preemption 恢复策略："recompute" 或 "hybrid_swap"（仅 Qwen3.5 text-only）。
    # "auto" 在 Qwen3.5 上解析为 "hybrid_swap"，否则 "recompute"；显式值
    # 不满足条件时报错，不回退。与 CUDA graph 可共存，传输排在 capture 之外
    # （hybrid/swap.py 入口断言）。swap 只在抢占发生时才动，与 prefix cache 正交：换出保留
    # 内容哈希，换回复用仍驻留的同内容块；H2D 按 chunk，只有被覆盖的块会 scatter 回 KV。
    preemption_recovery: str = "auto"
    hybrid_swap_max_checkpoints: int = 1
    hybrid_swap_overflow: str = "recompute"
    # KV checkpoint 的搬运与 host 驻留粒度（字节）。不足一个 block 时分配期报错，
    # 不向上取整以免突破预算；GDN state 沿 token 轴不可分块。
    hybrid_swap_chunk_bytes: int = 16 * 2**20
    # hybrid_swap 的 pinned-host 总预算（KV、GDN、index）。None 为 auto：hybrid_swap 生效时
    # 解析为 ``HYBRID_SWAP_HOST_BYTES_AUTO``（2 GiB，README 表 3 的实测预算）；显式值必须为正。
    hybrid_swap_host_bytes: int | None = None
    # None 为 FP16；"int8" 是在线对照，W8A8 模式只接受 compressed-tensors 产物。
    # 输入别名 "w8a8" 在 preflight 中规范化为 "w8a8_int8"。
    quantization: str | None = None
    # 仅正式 W8A8 路径有值；inspect 在模型/CUDA 参数分配前完成。
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(init=False, default=None, repr=False)
    w8a8_producer_fusion: bool = True
    w8a8_int8_producer_backend: str | None = None
    # W8A8 FP8 producer/激活量化后端；Triton 与 CUDA 共享同一数值契约。
    w8a8_fp8_producer_backend: str | None = None
    # W8A8 INT8 GEMM 后端；三者共享数学契约。Cutlass 要求 K 为 16 的倍数，
    # 不满足时显式报错，不回退。
    w8a8_int8_gemm_backend: str | None = None
    # W8A8 FP8 GEMM 后端；"triton" 预设固定解析为 triton_epilogue，"cutlass" 预设
    # 固定解析为 cutlass。scaled_mm/cuda 必须显式选择；显式后端不可用时直接报错。
    w8a8_fp8_gemm_backend: str | None = None
    # 投机解码。speculative=False 时行为与非投机完全一致。
    speculative: bool = False
    # "ngram" 为 CPU prompt lookup；"eagle3" 由 ModelRunner 使用目标前向特征提案。
    speculative_method: str = "ngram"
    # EAGLE-3 draft checkpoint 目录；speculative_method="eagle3" 时必填。
    eagle3_model: str | None = None
    num_speculative_tokens: int = 4  # 每步最多提案的 draft token 数 K
    ngram_max: int = 3  # 后缀匹配最大阶
    ngram_min: int = 2  # 后缀匹配最小阶
    # 跨序列共享 draft 语料的容量上限（有界 LRU，防止长期运行无限膨胀）
    ngram_corpus_max_entries: int = 65536
    # 单序列 EAGLE-3 draft KV 上限；None 使用 max_model_len。
    # 超限直接报错，不能截断上下文。
    eagle3_draft_kv_max_tokens: int | None = None

    def __post_init__(self) -> None:
        run_preflight(
            self,
            auto_config_loader=AutoConfig.from_pretrained,
            artifact_inspector=inspect_quant_artifact,
        )
