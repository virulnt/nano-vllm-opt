import json
import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from transformers import AutoConfig

from myvllm.engine.kv_quant import (
    CANONICAL_KVCACHE_DTYPES,
    KVQuantMode,
    get_kv_quant_mode,
    normalize_kvcache_dtype,
)
from myvllm.quant.compressed_tensors import inspect_quant_artifact
from myvllm.quant.scheme import FORMAT_TO_EXECUTION_PLAN

logger = logging.getLogger("myvllm.config")

if TYPE_CHECKING:
    from myvllm.quant.compressed_tensors import QuantArtifactMetadata


def _cuda_gdn_decode_frontend_error(config: "Config") -> str | None:
    """返回 CUDA GDN decode frontend 的静态能力矩阵拒绝原因。

    只判断配置期就能确定的模型、几何与 dtype；GPU 架构由 ModelRunner 检查，实际张量
    契约由 native wrapper 检查。三层各查各的，不互相假定对方已经查过。
    """
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3_5ForCausalLM" not in architectures:
        return "CUDA GDN decode frontend 只支持 Qwen3.5 text-only"
    if config.tensor_parallel_size != 1:
        return "CUDA GDN decode frontend 只支持 tensor_parallel_size=1"
    geometry = (
        getattr(config.hf_config, "linear_num_key_heads", None),
        getattr(config.hf_config, "linear_num_value_heads", None),
        getattr(config.hf_config, "linear_key_head_dim", None),
        getattr(config.hf_config, "linear_value_head_dim", None),
        getattr(config.hf_config, "linear_conv_kernel_dim", None),
    )
    if geometry != (16, 32, 128, 128, 4):
        return (
            "CUDA GDN decode frontend v1 要求 linear key/value heads、key/value head dim 与 conv "
            f"kernel 宽度为 16/32/128/128/4，当前 {geometry}"
        )
    if getattr(config.hf_config, "dtype", None) is not torch.bfloat16:
        return (
            "CUDA GDN decode frontend v1 只支持 BF16 activation 与 conv state，当前 "
            f"{getattr(config.hf_config, 'dtype', None)}"
        )
    return None


def _cuda_decode_qkv_preprocess_error(config: "Config") -> str | None:
    """返回 CUDA decode QK 融合的静态能力矩阵拒绝原因。"""
    architectures = getattr(config.hf_config, "architectures", None) or []
    if "Qwen3ForCausalLM" not in architectures:
        return "CUDA decode QK preprocess 只支持 Qwen3ForCausalLM"
    mode = get_kv_quant_mode(config.kvcache_dtype)
    if mode not in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        return "CUDA decode QK preprocess 只支持 INT8/FP8 per-token-head KV"
    if config.tensor_parallel_size != 1:
        return "CUDA decode QK preprocess 只支持 tensor_parallel_size=1"
    if config.kvcache_block_size != 16:
        return "CUDA decode QK preprocess v1 要求 kvcache_block_size=16"
    geometry = (
        getattr(config.hf_config, "num_attention_heads", None),
        getattr(config.hf_config, "num_key_value_heads", None),
        getattr(config.hf_config, "head_dim", None),
    )
    if geometry != (32, 8, 128):
        return f"CUDA decode QK preprocess v1 要求 Q/KV heads/head_dim=32/8/128，当前 {geometry}"
    if getattr(config.hf_config, "attention_bias", True):
        return "CUDA decode QK preprocess 不支持 QKV bias"
    if getattr(config.hf_config, "dtype", None) not in (
        None,
        "float16",
        "bfloat16",
        torch.float16,
        torch.bfloat16,
    ):
        return "CUDA decode QK preprocess 只支持 FP16/BF16 model dtype"
    rope_scaling = getattr(config.hf_config, "rope_scaling", None)
    if rope_scaling and (
        rope_scaling.get("rope_type", "default") != "default" or set(rope_scaling) - {"rope_type", "rope_theta"}
    ):
        return "CUDA decode QK preprocess v1 不支持 rope_scaling/YaRN"
    if config.attention_backend not in ("triton", "cuda"):
        return "CUDA decode QK preprocess consumer 只支持 triton/cuda"
    return None


@dataclass(slots=True)
class Config:
    """引擎启动配置及执行路径不变量的集中校验入口。

    模型产物、量化模式、KV dtype、attention backend 与实验特性必须在这里形成
    自洽组合；下游 runner 和 layer 可以据此拒绝 silent fallback。
    """

    model: str
    max_num_batched_tokens: int = 16384  # 单次迭代的吞吐边界
    max_num_seqs: int = 512
    max_model_len: int = 4096  # 模型的上下文极限
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1  # "未设置" 哨兵；LLMEngine 用 tokenizer.eos_token_id 覆盖。0 是真实 token id，不能作默认
    kvcache_block_size: int = 16
    # KV Cache payload 精度，规范名见 `myvllm/engine/kv_quant.py`：
    #   "fp16"                （模型 dtype，默认）
    #   "int8_per_token_head" （分页 8-bit payload + per-token-per-KV-head 缩放页）
    #   "fp8_per_token_head"  （同上，payload 为 FP8 E4M3）
    # "int8" 是 "int8_per_token_head" 的输入别名，__post_init__ 就地规范化。
    kvcache_dtype: str = "fp16"
    num_kvcache_blocks: int = -1
    # attention 后端（全链路 prefill+decode）："triton"（默认）| "cuda"（原生）|
    # "flash_attn"（仅原精度对比基线，需装库）。
    # 算子后端主开关：为下面各子字段提供默认值，子字段显式传入时优先，解析在
    # __post_init__ 完成并记入日志（声明式默认值来源，不是运行期 fallback）。
    #   "triton"            全部走 Triton（历史默认，可显式传入以复现旧行为）
    #   "cuda" / "cutlass"  性能优先：逐算子族在手写 CUDA 与 CUTLASS 间取实测更快的
    #                       一个（当前默认）；两键当前解析结果相同，理由见
    #                       _OPERATOR_BACKEND_DEFAULTS
    # 默认脱离 Triton 是 CUTLASS/CUDA 迁移完成后的明确决定，分档取舍的冻结结论边界见
    # docs/optimization-report.md。要强制某个算子族走
    # 特定实现（数值对拍、复现旧路径）请显式传对应子字段，子字段一律压过主开关。
    operator_backend: str = "cutlass"
    attention_backend: str | None = None
    # Qwen3 decode Q/K Norm + RoPE + 量化 KV 写侧。默认 "auto" 在下方静态冻结
    # 矩阵内解析为 "cuda"，其他配置解析为 "unfused"；这是调用方明确选定的默认
    # 策略，而非运行时 fallback。显式 "cuda" 不支持时一律报错。
    decode_qkv_preprocess_backend: str = "auto"
    # Qwen3.5 GDN decode frontend（conv state 更新 + SiLU + 连续 grouped QKV）。
    # 不设 "auto"：它改变的是持久 conv state 的写入路径，默认必须是既有 PyTorch 实现，
    # 显式选 "cuda" 而能力矩阵不满足时一律报错，不按 shape 或性能猜测派发。
    gdn_decode_frontend_backend: str = "unfused"
    # Active KV eviction 是严重压力下的最后一级回收；该字段是有损驱逐不可突破的
    # context retention floor（None=关闭），不是每序列固定预算或常规压缩目标。
    kv_eviction_min_retained_tokens: int | None = None
    kv_eviction_high_watermark: float = 0.95
    kv_eviction_low_watermark: float = 0.90
    # 最近多少 scheduler step 内至少发生多少次 preemption，才证明系统已在付
    # recompute 代价并允许进入 CRITICAL。
    kv_eviction_preemption_window: int = 32
    kv_eviction_preemption_threshold: int = 2
    # 近期窗口：保护最近 W 个已封闭块。默认 32（对应 32*16=512 token），保护的是
    # "最近约 512 token"这个 token 数语义；不是"保护最近 2 个块"这个块数语义——
    # 后者在 16 粒度下只等价 32 token，保护强度形同虚设。
    kv_eviction_recent_window: int = 32
    # 生产路径只保留 V/K page-mean score，不再携带滑动窗口等多策略分支。
    kv_eviction_strategy: str = "score"
    # Prefix Cache 替换策略：决定 ref_count 归零的空闲块被覆盖的顺序。与
    # kv_eviction_*（active KV 的有损驱逐）是两套独立机制，不共享 victim 分数，
    # 命名空间也刻意分开。取值见 myvllm/engine/prefix_cache.py：
    #   "legacy" 空闲块 FIFO 复用（抽象化之前的历史行为，回归基线）
    #   "lru"    严格 last-access LRU（显式基线）
    #   "arc"    Adaptive Replacement Cache（默认），用 ghost history 在线平衡 recency
    #            与 frequency；label-free，不需要上游打 workload 标签
    # 默认取 arc：它保留 lru 的纯空块优先语义，并把已观测的高压前缀复用收益用于
    # 常规请求；需要固定 recency 基线时必须显式传 "lru"。
    prefix_cache_eviction_policy: str = "arc"
    enable_prefix_cache: bool = True
    # 含 linear_attention 的模型（Qwen3.5）额外需要一份 GDN state 检查点池，前缀命中
    # 才能从中途起算。一份快照的字节数与它覆盖多少 token 无关（Qwen3.5-4B 上 49.5 MiB，
    # 相当于 6.2 个 256-token KV block），因此间隔必须远大于 block size，并作为独立
    # 开关而不是从 kvcache_block_size 推导。interval 必须是 kvcache_block_size 的整数
    # 倍：检查点边界要正好落在一个封闭块的末尾，才能直接复用链式块哈希作为身份。
    # 默认 4096 token / 8 槽位 ≈ 396 MiB，覆盖 32K token 的不同前缀点。
    hybrid_state_cache_slots: int = 8
    hybrid_state_cache_interval: int = 4096
    # GDN 检查点的 CPU 层（V3-A）：0 表示关闭，是默认。正数是 pinned GDN 张量的
    # **总字节预算**，份数 = floor(预算 / 单份字节数)，装不下一份直接启动失败。
    # 与 hybrid_swap_host_bytes 是两个互不借用的池：那个装 swap 的 KV+GDN 页、
    # 绑定被冻结的请求；这个只装 prefix 检查点的 GDN、内容寻址、可被任意请求命中。
    # 两者语义不同，共用一个预算会让「谁挤掉了谁」不可解释，因此刻意分开。
    hybrid_state_host_bytes: int = 0
    # 同时在飞的 capture/restore 各需一份独立的连续 GPU staging：快照必须先在
    # compute stream 上 D2D 到这里才能异步 D2H，否则下一步前向会覆盖 source
    # （swap 那条路径读的是已冻结的请求，没有这个约束）。每份约等于一份检查点的
    # 显存，必须在推导 KV block 数之前扣除，不能等 KV 池吃满显存后再补分配；只在
    # ``hybrid_state_host_bytes > 0`` 时才扣，所以关闭 CPU 层时这个值不占任何显存。
    #
    # **默认取 2 而不是 1：一份 staging 无法流水线。** 传输在本步 postprocess 发起、
    # 下一步 schedule 开头的 ``poll_host_captures`` 才回收，两者之间几乎没有 GPU 时间
    # 流逝，于是下一步的检查点边界必然撞上 staging 仍在用而被跳过，隔一步丢一次。
    # 实测 seed 相位的检查点写入覆盖率（Qwen3.5-4B，6 篇 2048 token 文档）：
    #
    #     interval=512   staging=1 → 50% (12/24)   staging=2 → 100% (24/24)
    #     interval=1024  staging=1 → 92% (11/12)   staging=2 → 100% (12/12)
    #     interval=2048  staging=1 → 100% (6/6)    staging=2 → 100% (6/6)
    #
    # 损失与 ``max_num_seqs`` 无关（1/2/4 都是 50%），是单缓冲的结构性结果而不是并发
    # 争用，因此 staging=1 下没有任何配置手段能拿回来——调大 interval 只是把检查点变
    # 稀疏，用密度换覆盖率，不是修复。写入覆盖就是 CPU 层存在的理由，省这一份显存等于
    # 关掉一半的功能。
    hybrid_state_host_staging_slots: int = 2
    # **测量对照开关**：False 时 CPU 层照常 capture，但查找侧看不见它，等价于
    # 「只付写入税、不拿回填收益」。用来把 write-through 的成本与更深命中的收益
    # 拆开量化（见 spec §7 的 B 臂）。它改变执行路径，因此必须在 Config 里显式声明
    # 而不是由 benchmark 伸手改内部状态。生产配置不要动它。
    hybrid_state_host_lookup: bool = True
    # **测量对照开关**：True 时命中 CPU 检查点的请求在准入处**同步**等 H2D 落地，
    # 而不是让出一步走异步恢复队列。用来把「更深命中本身值多少」与「异步机制值多少」
    # 拆开（spec §7 的 C 臂）。它会阻塞调度线程，生产配置不要开。
    hybrid_state_host_sync_restore: bool = False
    # Request preemption 的恢复策略。hybrid_swap 只为 Qwen3.5 text-only 的完整
    # Attention KV + GDN persistent state checkpoint 开放；不会悄悄退化为 recompute。
    preemption_recovery: str = "recompute"
    hybrid_swap_max_checkpoints: int = 1
    hybrid_swap_overflow: str = "recompute"
    # KV checkpoint 的搬运与 host 驻留粒度，按字节表达。被约束的是 GPU staging 的
    # 字节数，而 block 的字节数随 kvcache_block_size 变化（Qwen3.5 的 fp16 KV 强制
    # 256），所以用块数表达会让同一个默认值在不同 block size 下相差 16 倍。
    # 装不下一个 block 时在 KV cache 分配期报错（chunk_blocks_for_budget），不向上取整：
    # 取整会让实际 staging 超出这里给的字节数，预算本身就失效了。这里只能校验 >= 1，
    # 单块字节数要到 hf_config / kvcache_dtype 齐备后才算得出来。
    # GDN state 不参与分块：它沿 token 轴不可分割。
    hybrid_swap_chunk_bytes: int = 16 * 2**20
    # pinned host 统一页池（KV + GDN）的总字节预算；仅启用 hybrid_swap 时必须
    # 显式给出正数。index_host 也从该预算扣除，不再按 checkpoint 数自动扩容。
    hybrid_swap_host_bytes: int | None = None
    # 量化模式（默认 None=fp16）：
    #   "int8"      在线对照路径：加载 FP 权重后 per-channel 量化，激活 per-token 动态 int8
    #   "w8a8_int8" 离线交付路径：直载 compressed-tensors int-quantized 正式产物 + producer fusion
    #   "w8a8_fp8"  离线交付路径：直载 compressed-tensors float-quantized（FP8_DYNAMIC）正式产物
    # "w8a8" 是 "w8a8_int8" 的输入别名，__post_init__ 就地规范化，写法逐字对齐
    # kvcache_dtype 的 "int8" → "int8_per_token_head"（见 myvllm/engine/kv_quant.py）。
    quantization: str | None = None
    # 仅正式 W8A8 路径有值；inspect 在模型/CUDA 参数分配前完成。
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(init=False, default=None, repr=False)
    w8a8_producer_fusion: bool = True
    w8a8_int8_producer_backend: str | None = None
    # FP8 producer 融合核（RMSNorm/SiLU + per-token FP8 量化）与未融合路径的激活量化
    # 后端（仅 quantization="w8a8_fp8" 时生效）："triton" | "cuda"。
    # 两者共享同一数值契约（±Inf 饱和到 ±448、NaN 原样透传且不污染同行 scale），
    # 各自独立对齐 operators/fused_quant/pytorch/producer_fp8.py。
    w8a8_fp8_producer_backend: str | None = None
    # INT8 GEMM 后端选择（仅 quantization="w8a8_int8" 时生效）：
    #   "triton"   自研 Triton 融合尾声，按 M 分桶 autotune
    #   "cuda"     手写 dp4a blocktiling，host 侧按 M 在 64x64/128x128 tile 间选择
    #   "cutlass"  CUTLASS IMMA tensor core + EVT 融合反量化，固定 128x128x64 tile
    # 三者数学契约相同（见 operators/gemm/__init__.py），各自独立对齐 float64 oracle。
    # 无隐式回退：cutlass 要求 K 为 16 元素倍数，不满足时在 can_implement 阶段显式报错。
    w8a8_int8_gemm_backend: str | None = None
    # FP8 GEMM 后端选择（仅 quantization="w8a8_fp8" 时生效）：
    #   "auto_probe"       实测 scaled_mm/triton_epilogue 在本层真实 (N,K) 形状/代表性 M
    #                      上的吞吐后选路；cutlass/cuda 不参与探测，只能显式选择
    #   "scaled_mm"        强制走 torch._scaled_mm（后端 A，仅验证过 bf16 输出）
    #   "triton_epilogue"  强制走自研 Triton 融合尾声（后端 B）
    #   "cutlass"          强制走 CUTLASS Sm89 E4M3 tensor op + EVT 融合反量化
    #   "cuda"             强制走手写 Ada SM89 FP8 kernel
    # auto_probe 之外无隐式回退：显式选中的后端不可用（如 scaled_mm 撞上 fp16 输出的
    # 已知数值缺陷、cutlass 撞上非 sm_89 设备）会直接报错，不会静默换路径。
    w8a8_fp8_gemm_backend: str | None = None
    # 投机解码。speculative=False 时行为与非投机完全一致。
    speculative: bool = False
    # draft 提案方法。"ngram" 是纯 CPU 的 prompt-lookup；"eagle3" 是引擎集成版
    # （scheduler 只预留槽位，真实 draft 在 ModelRunner.run_speculative 里用目标
    # 前向的融合特征算出）。
    speculative_method: str = "ngram"
    # EAGLE-3 draft checkpoint 目录；speculative_method="eagle3" 时必填。
    eagle3_model: str | None = None
    num_speculative_tokens: int = 4  # 每步最多提案的 draft token 数 K
    ngram_max: int = 3  # 后缀匹配最大阶
    ngram_min: int = 2  # 后缀匹配最小阶
    # 跨序列共享 draft 语料的容量上限（有界 LRU，防止长期运行无限膨胀）
    ngram_corpus_max_entries: int = 65536
    # 单序列 EAGLE-3 draft KV 的 token 数上限；None 时退化为 max_model_len
    # （draft KV 不接入 BlockManager，不会比目标序列本身更长）。超限在
    # Eagle3Proposer.advance 里显式报错，不做静默窗口截断——截断会改变 draft
    # 看到的上下文，属于 CLAUDE.md 禁止的 silent fallback。
    eagle3_draft_kv_max_tokens: int | None = None

    # operator_backend -> 各子字段默认值。GEMM 与 producer 字段只在对应 quantization
    # 下才被主开关填成非 triton 值：它们的既有断言要求非默认值必须搭配对应的
    # quantization，否则 `operator_backend="cutlass"` 在未量化模型上会直接报错。
    _OPERATOR_BACKEND_DEFAULTS = {  # noqa: RUF012
        "triton": {
            "attention_backend": "triton",
            "w8a8_int8_producer_backend": "triton",
            "w8a8_fp8_producer_backend": "triton",
            "w8a8_int8_gemm_backend": "triton",
            "w8a8_fp8_gemm_backend": "auto_probe",
        },
        # "cuda"/"cutlass" 当前逐字段解析结果相同（两键分开写因为相同来自实测而非
        # 设计不变式，某算子族反超时只改一行）。GEMM 均指向 cutlass 而非手写 CUDA
        # GEMM（operators/gemm/cuda、operators/quant_fp8/cuda）：后者结构性慢于
        # tensor core 路线，是数值对拍用的 correctness-first 基线；历史逐 shape
        # 原始表已在冻结阶段清理。要用手写 CUDA GEMM
        # 请显式传 w8a8_int8_gemm_backend="cuda" / w8a8_fp8_gemm_backend="cuda"。
        "cuda": {
            "attention_backend": "cuda",
            "w8a8_int8_producer_backend": "cuda",
            "w8a8_fp8_producer_backend": "cuda",
            "w8a8_int8_gemm_backend": "cutlass",
            "w8a8_fp8_gemm_backend": "cutlass",
        },
        "cutlass": {
            "attention_backend": "cuda",
            "w8a8_int8_producer_backend": "cuda",
            "w8a8_fp8_producer_backend": "cuda",
            "w8a8_int8_gemm_backend": "cutlass",
            "w8a8_fp8_gemm_backend": "cutlass",
        },
    }

    # 仅在对应 quantization 下才由主开关填值的字段。
    _QUANT_SCOPED_BACKEND_FIELDS = {  # noqa: RUF012
        "w8a8_int8_producer_backend": "w8a8_int8",
        "w8a8_int8_gemm_backend": "w8a8_int8",
        "w8a8_fp8_producer_backend": "w8a8_fp8",
        "w8a8_fp8_gemm_backend": "w8a8_fp8",
    }

    def _resolve_operator_backend(self) -> None:
        """把 None 的后端子字段解析成具体值，并记录解析结果。

        显式传入的子字段一律优先——这正是子字段默认值取 ``None`` 而不是 ``"triton"``
        的原因：用 ``"triton"`` 作默认就无法区分"用户显式要 Triton"和"用户没传"，
        `operator_backend="cutlass"` 会静默覆盖前者。

        解析结果写进日志（照 ``decode_qkv_preprocess_backend="auto"`` 的既有先例），
        让"这次实际走哪条路径"始终是日志可查的事实，而不是从配置反推。
        """
        if self.operator_backend not in self._OPERATOR_BACKEND_DEFAULTS:
            raise ValueError(
                f"operator_backend 必须是 {tuple(self._OPERATOR_BACKEND_DEFAULTS)} 之一，实际 {self.operator_backend!r}"
            )
        defaults = self._OPERATOR_BACKEND_DEFAULTS[self.operator_backend]
        triton_defaults = self._OPERATOR_BACKEND_DEFAULTS["triton"]

        resolved: dict[str, str] = {}
        for name, value in defaults.items():
            if getattr(self, name) is not None:
                continue  # 显式传入优先，主开关不覆盖
            required = self._QUANT_SCOPED_BACKEND_FIELDS.get(name)
            if required is not None and self.quantization != required:
                # 该字段在当前 quantization 下不生效，保持历史默认，避免触发
                # "非默认值必须搭配对应 quantization" 的断言。
                setattr(self, name, triton_defaults[name])
                continue
            setattr(self, name, value)
            resolved[name] = value

        if self.operator_backend != "triton":
            logger.info(
                "operator_backend=%r 解析为 %s（未列出的字段为显式传入或不适用于 quantization=%r）",
                self.operator_backend,
                resolved,
                self.quantization,
            )

    def __post_init__(self):
        assert os.path.isdir(self.model)
        # 2 的幂且 >= 16：16 是 vLLM 上游默认粒度与 Triton tile 对齐下界，
        # 2 的幂是 BLOCK_N = min(64, block_size) 动态推导与 warp 对齐的前提。
        assert self.kvcache_block_size >= 16 and (self.kvcache_block_size & (self.kvcache_block_size - 1)) == 0
        # 别名先规范化再断言：下游一律按规范名或 KVQuantMode 判路径，
        # 不再有第二处知道 "int8" 这个历史名字。
        canonical = normalize_kvcache_dtype(self.kvcache_dtype)
        if canonical != self.kvcache_dtype:
            logger.info("kvcache_dtype %r 规范化为 %r", self.kvcache_dtype, canonical)
            self.kvcache_dtype = canonical
        assert self.kvcache_dtype in CANONICAL_KVCACHE_DTYPES
        # "cuda" 的 FP16/BF16、INT8 与 FP8 KV 写入/decode 都经原生实现接进引擎；
        # INT8/FP8 的 prefix/chunked paged prefill 也直接读 payload、FP32 scale 页和 block table。
        # 量化 paged-prefill 仍为 correctness-first；INT8/FP8 decode 已接入原生 CUDA
        # warp 协作实现。backend 只按显式解析结果派发，不做运行时 fallback。
        if self.decode_qkv_preprocess_backend not in ("auto", "unfused", "cuda"):
            raise ValueError("decode_qkv_preprocess_backend 必须是 'auto'、'unfused' 或 'cuda'")
        if self.gdn_decode_frontend_backend not in ("unfused", "cuda"):
            raise ValueError("gdn_decode_frontend_backend 必须是 'unfused' 或 'cuda'")
        if self.quantization == "w8a8":
            logger.info("quantization %r 规范化为 %r", "w8a8", "w8a8_int8")
            self.quantization = "w8a8_int8"
        assert self.quantization in (None, "int8", "w8a8_int8", "w8a8_fp8")
        self._resolve_operator_backend()
        assert self.attention_backend in ("flash_attn", "triton", "cuda")
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.kv_eviction_recent_window >= 0
        if not 0.0 <= self.kv_eviction_low_watermark < self.kv_eviction_high_watermark <= 1.0:
            raise ValueError("KV eviction watermark 必须满足 0 <= low < high <= 1")
        if self.kv_eviction_preemption_window < 1:
            raise ValueError("KV eviction preemption window 必须 >= 1")
        if self.kv_eviction_preemption_threshold < 1:
            raise ValueError("KV eviction preemption threshold 必须 >= 1")
        if self.kv_eviction_strategy != "score":
            raise ValueError("KV eviction 生产策略只支持 score")
        if self.kv_eviction_min_retained_tokens is not None:
            # score 页与 payload 解耦：原精度及两种量化 KV 都按同一物理 slot/head
            # 生命周期统计 V/K 范数比，不能因 payload dtype 而改变驱逐语义。
            # speculative 路径保持 block-boundary draft 限长；rejected 槽的静态分数
            # 随后续物理重写幂等覆盖，开放尾块在封闭前不进入 eviction 候选。
            # 决策读 rank0 的分数分片，tp>1 的跨卡聚合未实现，显式拒绝
            assert self.tensor_parallel_size == 1, "KV 驱逐仅支持 tp=1"
            assert self.kv_eviction_min_retained_tokens >= self.kvcache_block_size, (
                "KV eviction retention floor 必须至少为一个 block size"
            )
            assert self.kv_eviction_min_retained_tokens % self.kvcache_block_size == 0, (
                "KV eviction retention floor 必须对齐 block size"
            )
        if self.prefix_cache_eviction_policy not in ("legacy", "lru", "arc"):
            raise ValueError(
                "prefix_cache_eviction_policy 必须是 'legacy'、'lru' 或 'arc'，"
                f"实际 {self.prefix_cache_eviction_policy!r}"
            )
        if self.preemption_recovery not in ("recompute", "hybrid_swap"):
            raise ValueError("preemption_recovery 必须是 'recompute' 或 'hybrid_swap'")
        if self.hybrid_swap_max_checkpoints < 1:
            raise ValueError("hybrid_swap_max_checkpoints 必须 >= 1")
        if self.hybrid_swap_overflow not in ("recompute", "reject"):
            raise ValueError("hybrid_swap_overflow 必须是 'recompute' 或 'reject'")
        if self.hybrid_state_cache_slots < 1:
            raise ValueError("hybrid_state_cache_slots 必须 >= 1")
        if self.hybrid_state_cache_interval < self.kvcache_block_size:
            raise ValueError(
                f"hybrid_state_cache_interval 必须 >= kvcache_block_size={self.kvcache_block_size}，"
                f"实际 {self.hybrid_state_cache_interval}"
            )
        if type(self.hybrid_state_host_bytes) is not int or self.hybrid_state_host_bytes < 0:
            raise ValueError("hybrid_state_host_bytes 必须是非负整数（0 表示关闭 host 层）")
        if type(self.hybrid_state_host_staging_slots) is not int or self.hybrid_state_host_staging_slots < 1:
            raise ValueError("hybrid_state_host_staging_slots 必须 >= 1")
        if type(self.hybrid_state_host_lookup) is not bool:
            raise TypeError("hybrid_state_host_lookup 必须是 bool")
        if type(self.hybrid_state_host_sync_restore) is not bool:
            raise TypeError("hybrid_state_host_sync_restore 必须是 bool")
        if self.hybrid_state_cache_interval % self.kvcache_block_size:
            raise ValueError(
                f"hybrid_state_cache_interval 必须是 kvcache_block_size={self.kvcache_block_size} "
                f"的整数倍，实际 {self.hybrid_state_cache_interval}"
            )
        if self.hybrid_swap_chunk_bytes < 1:
            raise ValueError("hybrid_swap_chunk_bytes 必须 >= 1")
        if self.hybrid_swap_host_bytes is not None:
            if type(self.hybrid_swap_host_bytes) is not int:
                raise TypeError("hybrid_swap_host_bytes 必须为正整数或 None")
            if self.hybrid_swap_host_bytes < 1:
                raise ValueError("hybrid_swap_host_bytes 必须为正整数或 None")
        if self.preemption_recovery == "hybrid_swap" and self.hybrid_swap_host_bytes is None:
            raise ValueError(
                "preemption_recovery='hybrid_swap' 必须显式设置正数 hybrid_swap_host_bytes"
            )
        assert self.speculative_method in ("ngram", "eagle3")
        assert self.num_speculative_tokens >= 1
        assert self.ngram_max >= self.ngram_min >= 1
        assert self.ngram_corpus_max_entries >= 1
        if type(self.w8a8_producer_fusion) is not bool:
            raise TypeError("w8a8_producer_fusion 必须是 bool")
        if self.w8a8_int8_producer_backend not in ("triton", "cuda"):
            raise ValueError("w8a8_int8_producer_backend 必须是 'triton' 或 'cuda'")
        if self.w8a8_int8_gemm_backend not in ("triton", "cuda", "cutlass"):
            raise ValueError("w8a8_int8_gemm_backend 必须是 'triton'、'cuda' 或 'cutlass'")
        if self.w8a8_fp8_producer_backend not in ("triton", "cuda"):
            raise ValueError("w8a8_fp8_producer_backend 必须是 'triton' 或 'cuda'")
        assert self.w8a8_fp8_gemm_backend in (
            "auto_probe",
            "scaled_mm",
            "triton_epilogue",
            "cutlass",
            "cuda",
        )
        # 正式 compressed-tensors 产物只能走严格 W8A8 loader；避免调用方漏传开关后
        # 按 FP 参数构造模型，直到 copy 时才因 dtype/显存峰值失败。
        #
        # 两层判路：这里只用顶层 format 字符串做一次廉价预判——它只描述
        # 存储契约，不是量化语义的事实源——决定要不要调用较重的
        # inspect_quant_artifact；量化语义（QuantScheme 匹配）的权威校验在
        # inspect_quant_artifact 内部完成，与显式传参冲突时两处都会报错。
        config_path = os.path.join(self.model, "config.json")
        try:
            with open(config_path, encoding="utf-8") as handle:
                raw_quant = json.load(handle).get("quantization_config")
        except (OSError, json.JSONDecodeError, AttributeError):
            raw_quant = None
        detected_plan = None
        if isinstance(raw_quant, dict) and raw_quant.get("quant_method") == "compressed-tensors":
            detected_plan = FORMAT_TO_EXECUTION_PLAN.get(raw_quant.get("format"))
        if detected_plan is not None:
            expected_quantization = detected_plan.value
            if self.quantization is None:
                self.quantization = expected_quantization
            elif self.quantization != expected_quantization:
                raise ValueError(
                    f"compressed-tensors {raw_quant.get('format')!r} 产物必须使用 "
                    f"quantization={expected_quantization!r}，当前传入 {self.quantization!r}"
                )
        if self.w8a8_fp8_gemm_backend != "auto_probe" and self.quantization != "w8a8_fp8":
            raise ValueError("w8a8_fp8_gemm_backend 显式指定后端只能与 quantization='w8a8_fp8' 同时使用")
        if self.w8a8_int8_producer_backend != "triton" and self.quantization != "w8a8_int8":
            raise ValueError("w8a8_int8_producer_backend='cuda' 只能与 quantization='w8a8_int8' 同时使用")
        if self.w8a8_int8_gemm_backend != "triton" and self.quantization != "w8a8_int8":
            raise ValueError("w8a8_int8_gemm_backend 显式指定后端只能与 quantization='w8a8_int8' 同时使用")
        if self.w8a8_fp8_producer_backend != "triton" and self.quantization != "w8a8_fp8":
            raise ValueError("w8a8_fp8_producer_backend='cuda' 只能与 quantization='w8a8_fp8' 同时使用")
        if self.quantization in ("w8a8_int8", "w8a8_fp8"):
            self.quant_artifact_metadata = inspect_quant_artifact(
                self.model, tensor_parallel_size=self.tensor_parallel_size
            )
            # QuantScheme 匹配结果必须与 quantization 取值一致；两者不一致说明上面
            # 的廉价预判和 inspect 内部的权威校验对同一产物给出了不同答案，理论不可达。
            assert self.quant_artifact_metadata.execution_plan == self.quantization
        elif not self.w8a8_producer_fusion:
            raise ValueError("w8a8_producer_fusion 只能与 quantization='w8a8_int8'/'w8a8_fp8' 同时使用")
        loaded_hf_config = AutoConfig.from_pretrained(self.model)
        if getattr(loaded_hf_config, "model_type", None) == "qwen3_5":
            # 官方 4B checkpoint 是 multimodal wrapper；本阶段只实例化 language_model，
            # 下游统一消费扁平的 text config，避免各模块分别判断嵌套结构。
            self.hf_config = loaded_hf_config.text_config
            self.hf_config.architectures = ["Qwen3_5ForCausalLM"]
        else:
            self.hf_config = loaded_hf_config
        if type(self.enable_prefix_cache) is not bool:
            raise TypeError("enable_prefix_cache 必须是 bool")
        if "Qwen3_5ForCausalLM" in (getattr(self.hf_config, "architectures", None) or []):
            unsupported = []
            if self.tensor_parallel_size != 1:
                unsupported.append("tensor_parallel_size 必须为 1")
            if self.kvcache_dtype == "fp16":
                if self.attention_backend != "flash_attn":
                    unsupported.append("原精度 KV 要求 attention_backend='flash_attn'")
                if self.kvcache_block_size % 256 != 0:
                    unsupported.append("flash-attn paged decode 要求 kvcache_block_size 是 256 的倍数")
            elif self.kvcache_dtype == "fp8_per_token_head":
                if self.attention_backend != "triton":
                    unsupported.append("FP8 KV 要求 attention_backend='triton'")
            else:
                unsupported.append("kvcache_dtype 仅支持 'fp16' 或 'fp8_e4m3fn'")
            if self.quantization not in (None, "w8a8_int8", "w8a8_fp8"):
                unsupported.append("权重量化仅支持 compressed-tensors W8A8 INT8/FP8")
            if self.kv_eviction_min_retained_tokens is not None:
                unsupported.append("暂不支持 KV eviction")
            if self.speculative:
                unsupported.append("暂不支持 speculative decoding")
            if self.preemption_recovery == "hybrid_swap":
                if not self.enforce_eager:
                    unsupported.append("hybrid_swap 要求 enforce_eager=True")
                if self.enable_prefix_cache:
                    unsupported.append("hybrid_swap 要求 enable_prefix_cache=False")
            if self.hybrid_state_host_bytes:
                # host 检查点层是 prefix 复用的扩展，与 swap 的请求冻结语义互斥；
                # 首版也不开放 CUDA graph（异步传输要在 capture 之外排队）。
                if not self.enforce_eager:
                    unsupported.append("hybrid_state_host_bytes 要求 enforce_eager=True")
                if not self.enable_prefix_cache:
                    unsupported.append("hybrid_state_host_bytes 要求 enable_prefix_cache=True")
                if self.preemption_recovery != "recompute":
                    unsupported.append("hybrid_state_host_bytes 要求 preemption_recovery='recompute'")
            if unsupported:
                raise ValueError("Qwen3.5 text-only 配置不受支持：" + "；".join(unsupported))
        elif self.preemption_recovery == "hybrid_swap":
            raise ValueError("hybrid_swap 仅支持 Qwen3.5 text-only")
        elif self.hybrid_state_host_bytes:
            raise ValueError("hybrid_state_host_bytes 仅支持 Qwen3.5 text-only")
        if self.gdn_decode_frontend_backend == "cuda":
            gdn_frontend_error = _cuda_gdn_decode_frontend_error(self)
            if gdn_frontend_error:
                raise ValueError(gdn_frontend_error)
        cuda_preprocess_error = _cuda_decode_qkv_preprocess_error(self)
        if self.decode_qkv_preprocess_backend == "auto":
            # auto 是配置期、可审计的默认策略：只按静态能力矩阵选择，不在 ModelRunner
            # 或 kernel 错误后回退。GPU 架构仍由 ModelRunner 显式拒绝。
            self.decode_qkv_preprocess_backend = "unfused" if cuda_preprocess_error else "cuda"
            logger.info(
                "decode_qkv_preprocess_backend='auto' 解析为 %r%s",
                self.decode_qkv_preprocess_backend,
                f"（{cuda_preprocess_error}）" if cuda_preprocess_error else "",
            )
        elif self.decode_qkv_preprocess_backend == "cuda" and cuda_preprocess_error:
            raise ValueError(cuda_preprocess_error)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )  # 训练时确定的最大绝对上下文长度，由位置编码确认
        if self.speculative_method == "eagle3":
            # 只做"配置是否自洽"检查，不加载权重（真正加载在
            # myvllm/models/eagle3.py 的加载函数里，两处重复校验服务不同调用路径：
            # 这里更早失败，避免 Scheduler/ModelRunner 构造到一半才报错）。
            assert self.eagle3_model is not None and os.path.isdir(self.eagle3_model), (
                "speculative_method='eagle3' 需要提供存在的 eagle3_model 目录"
            )
            # draft KV 是每序列的普通张量，不接入 BlockManager 也不做跨卡切分；
            # Stage B 设计明确不做 TP（Global Constraints），跨卡组合未实现。
            assert self.tensor_parallel_size == 1, "speculative_method='eagle3' 不支持 tensor_parallel_size>1"
            eagle_config_path = os.path.join(self.eagle3_model, "config.json")
            with open(eagle_config_path, encoding="utf-8") as handle:
                eagle_hf_config = json.load(handle)
            for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"):
                target_value = getattr(self.hf_config, key)
                eagle_value = eagle_hf_config.get(key)
                assert eagle_value == target_value, (
                    f"EAGLE-3 checkpoint {key}={eagle_value!r} 与目标模型 {key}={target_value!r} 不一致"
                )
            if self.eagle3_draft_kv_max_tokens is None:
                self.eagle3_draft_kv_max_tokens = self.max_model_len
            assert self.eagle3_draft_kv_max_tokens >= 1
