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
    from myvllm.quant.dispatch import W8A8ExecutionProfile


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
        return (
            "CUDA decode QK preprocess v1 要求 Q/KV heads/head_dim=32/8/128，"
            f"当前 {geometry}"
        )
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
        rope_scaling.get("rope_type", "default") != "default"
        or set(rope_scaling) - {"rope_type", "rope_theta"}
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
    eos: int = (
        -1
    )  # "未设置" 哨兵；LLMEngine 用 tokenizer.eos_token_id 覆盖。0 是真实 token id，不能作默认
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
    # 算子后端主开关：为下面各子字段提供默认值，子字段显式传入时优先。
    #   "triton"            全部走 Triton（历史默认，可显式传入以复现旧行为）
    #   "cuda" / "cutlass"  性能优先：逐算子族在手写 CUDA 与 CUTLASS 之间取实测更快
    #                       的那一个（"cutlass" 是当前默认）
    # 主开关表达的是"要哪种性能取向"，不是"要哪个实现来源"：某个算子族只有一种实现
    # 时就取那一种，两种都有时按实测选。当前 "cuda" 与 "cutlass" 解析结果相同，
    # 理由见 _OPERATOR_BACKEND_DEFAULTS。要强制某个算子族走特定实现（数值对拍、
    # 复现历史路径）请显式传对应子字段，子字段一律压过主开关。
    # 这是**声明式的默认值来源**，解析在 __post_init__ 完成并记入日志，不是运行期
    # fallback：解析后每个子字段都是具体值，执行路径仍由子字段唯一决定。
    #
    # 默认不再依赖 Triton 是用户在 CUTLASS/CUDA 迁移完成后的明确决定。已知代价
    # （RTX 4070 SUPER 冷 L2 实测；热 L2 会因权重驻留测出超过 DRAM 峰值的假带宽，
    # 不能用来排序 backend）：
    #   - INT8/FP8 GEMM 在 decode 小 M 下曾因固定 128 宽 tile 只发 20 个 CTA 而比
    #     triton 慢 22%（INT8 四投影合计）/ 16%（FP8）。按 M 分档选 tile 后已收敛：
    #     M=1 四投影合计 cutlass/triton 为 INT8 1.012、FP8 1.015，M=512 不受影响
    #     （档位表与实测见两个 kernel 里的 kTileTable 注释）。分档的净收益在 CUDA
    #     graph decode 上可见：conc=1 TPOT 12.03 -> 11.03 ms、conc=8 13.79 ->
    #     12.77 ms；eager 解码被 CPU launch 挡在约 14.4 ms，测不出这段差异。
    #   - 小算子（per-token 量化、producer 融合、KV 写入）实测 cuda 快 2~3 倍。
    #   - attention decode 在 batch=1 时 triton 快约 8%，batch=8 时 cuda 快 1.42 倍。
    # 不是"处处更快"，是显式接受的权衡。需要旧复现路径时显式传
    # operator_backend="triton"。
    operator_backend: str = "cutlass"
    attention_backend: str | None = None
    # Qwen3 decode Q/K Norm + RoPE + 量化 KV 写侧。默认 "auto" 在下方静态冻结
    # 矩阵内解析为 "cuda"，其他配置解析为 "unfused"；这是调用方明确选定的默认
    # 策略，而非运行时 fallback。显式 "cuda" 不支持时一律报错。
    decode_qkv_preprocess_backend: str = "auto"
    # 块级 PagedEviction：每序列绝对保留 token 预算（None=关闭）。
    # 分数旁挂在独立 FP32 页：原精度 KV 与 per-token-head INT8/FP8 都可用；
    # 每个物理 slot/head 由 layer 0 覆盖、后续层累加，投机开放尾块不进入驱逐候选。
    kv_eviction_budget_tokens: int | None = None
    # 近期窗口：保护最近 W 个已封闭块。默认 32（对应 32*16=512 token），保护的是
    # "最近约 512 token"这个 token 数语义；不是"保护最近 2 个块"这个块数语义——
    # 后者在 16 粒度下只等价 32 token，保护强度形同虚设。
    kv_eviction_recent_window: int = 32
    # 受害者选择："score" 按 V/K 范数比的 page mean 选最低者；"oldest" 只作为
    # 滑动窗口对照基线。生产策略不再叠加 sink、top-q 或混合系数。
    kv_eviction_strategy: str = "score"
    # 量化模式（默认 None=fp16）：
    #   "int8"      在线对照路径：加载 FP 权重后 per-channel 量化，激活 per-token 动态 int8
    #   "w8a8_int8" 离线交付路径：直载 compressed-tensors int-quantized 正式产物 + producer fusion
    #   "w8a8_fp8"  离线交付路径：直载 compressed-tensors float-quantized（FP8_DYNAMIC）正式产物
    #   "w4a16"     权重 group int4 packed + group scale，激活保持 fp16
    # "w8a8" 是 "w8a8_int8" 的输入别名，__post_init__ 就地规范化，写法逐字对齐
    # kvcache_dtype 的 "int8" → "int8_per_token_head"（见 myvllm/engine/kv_quant.py）。
    quantization: str | None = None
    # 仅正式 W8A8 路径有值；inspect 在模型/CUDA 参数分配前完成。
    quant_artifact_metadata: "QuantArtifactMetadata | None" = field(
        init=False, default=None, repr=False
    )
    # Task 7 profile 只决定融合/未融合与服务路由建议，绝不触发运行期权重反量化。
    w8a8_dispatch_profile: str | None = None
    w8a8_dispatch_strict: bool = False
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
    w8a8_execution_profile: "W8A8ExecutionProfile | None" = field(
        init=False, default=None, repr=False
    )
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
    _OPERATOR_BACKEND_DEFAULTS = {
        "triton": {
            "attention_backend": "triton",
            "w8a8_int8_producer_backend": "triton",
            "w8a8_fp8_producer_backend": "triton",
            "w8a8_int8_gemm_backend": "triton",
            "w8a8_fp8_gemm_backend": "auto_probe",
        },
        # "cuda" 与 "cutlass" 都是"性能优先"取向，当前逐字段解析结果相同：GEMM 两种
        # 实现都有而 CUTLASS 的 tensor core (IMMA) 路线更快，其余算子族只有手写 CUDA
        # 实现。两个键分开写而不是共用一份 dict，是因为这种相同来自实测而非设计不变式
        # ——某个算子族的手写 CUDA 一旦反超，只改这里对应的一行。
        #
        # GEMM 不指向 operators/gemm/cuda 与 operators/quant_fp8/cuda 的理由是结构性的：
        # 前者的 dp4a 走 CUDA core（本卡峰值约 71 TOPS，对比 tensor core 标称 283 TOPS），
        # 实测比 cutlass 慢 3~6 倍；后者是每线程一个输出元素的 correctness-first V1，
        # 实测恒定约 265 GMAC/s，gate_up_proj 在 M=512 单次 98.3 ms（cutlass 0.41 ms）。
        # 两者都是数值对拍基线，要用它们请显式传 w8a8_int8_gemm_backend="cuda" /
        # w8a8_fp8_gemm_backend="cuda"，不经主开关。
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
    _QUANT_SCOPED_BACKEND_FIELDS = {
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
                "operator_backend 必须是 "
                f"{tuple(self._OPERATOR_BACKEND_DEFAULTS)} 之一，"
                f"实际 {self.operator_backend!r}"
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
                "operator_backend=%r 解析为 %s（未列出的字段为显式传入或不适用于 "
                "quantization=%r）",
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
            logger.info(
                "kvcache_dtype %r 规范化为 %r", self.kvcache_dtype, canonical
            )
            self.kvcache_dtype = canonical
        assert self.kvcache_dtype in CANONICAL_KVCACHE_DTYPES
        # "cuda" 的 FP16/BF16、INT8 与 FP8 KV 写入/decode 都经原生实现接进引擎；
        # INT8/FP8 的 prefix/chunked paged prefill 也直接读 payload、FP32 scale 页和 block table。
        # FP8 与量化 paged-prefill 均为 correctness-first，默认仍是 "triton"，不能因可选
        # backend 的存在改变既有复现路径。
        if self.decode_qkv_preprocess_backend not in ("auto", "unfused", "cuda"):
            raise ValueError(
                "decode_qkv_preprocess_backend 必须是 'auto'、'unfused' 或 'cuda'"
            )
        if self.quantization == "w8a8":
            logger.info("quantization %r 规范化为 %r", "w8a8", "w8a8_int8")
            self.quantization = "w8a8_int8"
        assert self.quantization in (None, "int8", "w4a16", "w8a8_int8", "w8a8_fp8")
        self._resolve_operator_backend()
        assert self.attention_backend in ("flash_attn", "triton", "cuda")
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.kv_eviction_recent_window >= 0
        if self.kv_eviction_budget_tokens is not None:
            # score 页与 payload 解耦：原精度及两种量化 KV 都按同一物理 slot/head
            # 生命周期统计 V/K 范数比，不能因 payload dtype 而改变驱逐语义。
            # speculative 路径保持 block-boundary draft 限长；rejected 槽的静态分数
            # 随后续物理重写幂等覆盖，开放尾块在封闭前不进入 eviction 候选。
            # 决策读 rank0 的分数分片，tp>1 的跨卡聚合未实现，显式拒绝
            assert self.tensor_parallel_size == 1, "KV 驱逐仅支持 tp=1"
            assert self.kv_eviction_budget_tokens % self.kvcache_block_size == 0
            budget_blocks = self.kv_eviction_budget_tokens // self.kvcache_block_size
            # prefill 收口时最后一页可能仍开放；预算至少要容纳 recent 后缀与该尾页，
            # 否则保护规则会让固定预算永久无法收敛。
            assert budget_blocks >= self.kv_eviction_recent_window + 1, (
                "KV 驱逐预算必须至少容纳 recent window 与一个开放尾块"
            )
            assert self.kv_eviction_strategy in ("score", "oldest")
        assert self.speculative_method in ("ngram", "eagle3")
        assert self.num_speculative_tokens >= 1
        assert self.ngram_max >= self.ngram_min >= 1
        assert self.ngram_corpus_max_entries >= 1
        if type(self.w8a8_dispatch_strict) is not bool:
            raise TypeError("w8a8_dispatch_strict 必须是 bool")
        if type(self.w8a8_producer_fusion) is not bool:
            raise TypeError("w8a8_producer_fusion 必须是 bool")
        if self.w8a8_int8_producer_backend not in ("triton", "cuda"):
            raise ValueError("w8a8_int8_producer_backend 必须是 'triton' 或 'cuda'")
        if self.w8a8_int8_gemm_backend not in ("triton", "cuda", "cutlass"):
            raise ValueError(
                "w8a8_int8_gemm_backend 必须是 'triton'、'cuda' 或 'cutlass'"
            )
        if self.w8a8_fp8_producer_backend not in ("triton", "cuda"):
            raise ValueError("w8a8_fp8_producer_backend 必须是 'triton' 或 'cuda'")
        assert self.w8a8_fp8_gemm_backend in (
            "auto_probe", "scaled_mm", "triton_epilogue", "cutlass", "cuda",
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
            raise ValueError(
                "w8a8_fp8_gemm_backend 显式指定后端只能与 quantization='w8a8_fp8' 同时使用"
            )
        if self.w8a8_int8_producer_backend != "triton" and self.quantization != "w8a8_int8":
            raise ValueError(
                "w8a8_int8_producer_backend='cuda' 只能与 quantization='w8a8_int8' 同时使用"
            )
        if self.w8a8_int8_gemm_backend != "triton" and self.quantization != "w8a8_int8":
            raise ValueError(
                "w8a8_int8_gemm_backend 显式指定后端只能与 quantization='w8a8_int8' 同时使用"
            )
        if self.w8a8_fp8_producer_backend != "triton" and self.quantization != "w8a8_fp8":
            raise ValueError(
                "w8a8_fp8_producer_backend='cuda' 只能与 quantization='w8a8_fp8' 同时使用"
            )
        if self.quantization in ("w8a8_int8", "w8a8_fp8"):
            self.quant_artifact_metadata = inspect_quant_artifact(
                self.model, tensor_parallel_size=self.tensor_parallel_size
            )
            # QuantScheme 匹配结果必须与 quantization 取值一致；两者不一致说明上面
            # 的廉价预判和 inspect 内部的权威校验对同一产物给出了不同答案，理论不可达。
            assert self.quant_artifact_metadata.execution_plan == self.quantization
            if self.quantization != "w8a8_int8" and (
                self.w8a8_dispatch_profile is not None or self.w8a8_dispatch_strict
            ):
                raise ValueError(
                    "w8a8_dispatch_profile/w8a8_dispatch_strict 目前只支持 "
                    "quantization='w8a8_int8'；FP8 的形状分区间派发 profile 尚未实现"
                )
            if self.w8a8_dispatch_profile is not None:
                from myvllm.quant.dispatch import load_w8a8_execution_profile

                profile_path = os.path.abspath(
                    os.path.expanduser(self.w8a8_dispatch_profile)
                )
                self.w8a8_execution_profile = load_w8a8_execution_profile(profile_path)
                self.w8a8_dispatch_profile = profile_path
            elif self.w8a8_dispatch_strict:
                raise ValueError("strict W8A8 benchmark 必须提供 w8a8_dispatch_profile")
        elif (
            self.w8a8_dispatch_profile is not None
            or self.w8a8_dispatch_strict
            or not self.w8a8_producer_fusion
        ):
            raise ValueError(
                "W8A8 dispatch profile 只能与 quantization='w8a8_int8'/'w8a8_fp8' 同时使用"
            )
        self.hf_config = AutoConfig.from_pretrained(self.model)
        cuda_preprocess_error = _cuda_decode_qkv_preprocess_error(self)
        if self.decode_qkv_preprocess_backend == "auto":
            # auto 是配置期、可审计的默认策略：只按静态能力矩阵选择，不在 ModelRunner
            # 或 kernel 错误后回退。GPU 架构仍由 ModelRunner 显式拒绝。
            self.decode_qkv_preprocess_backend = (
                "unfused" if cuda_preprocess_error else "cuda"
            )
            logger.info(
                "decode_qkv_preprocess_backend='auto' 解析为 %r%s",
                self.decode_qkv_preprocess_backend,
                f"（{cuda_preprocess_error}）" if cuda_preprocess_error else "",
            )
        elif self.decode_qkv_preprocess_backend == "cuda" and cuda_preprocess_error:
            raise ValueError(cuda_preprocess_error)
        # strict benchmark 在创建 process group 和分配模型参数前完成 ABI 预检；
        # ModelRunner 仍会在 rank device 上再次绑定，防止进程环境发生变化。
        if self.w8a8_execution_profile is not None and self.w8a8_dispatch_strict:
            from myvllm.quant.dispatch import bind_runtime, current_runtime_signature

            self.w8a8_execution_profile = bind_runtime(
                self.w8a8_execution_profile,
                current_runtime_signature(0),
                input_dtype=str(self.hf_config.dtype).removeprefix("torch."),
                strict=True,
            )
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )  # 训练时确定的最大绝对上下文长度， 由位置编码确认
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
