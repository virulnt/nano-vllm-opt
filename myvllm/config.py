import json
import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
    # attention 后端（全链路 prefill+decode）："triton"（kernel，默认）| "flash_attn"（对比基线，需装库）
    attention_backend: str = "triton"
    # 块级 PagedEviction：每序列绝对保留 token 预算（None=关闭）。
    # 分数来自 8-bit 融合写入核旁挂统计，per-token-head INT8/FP8 均可用；
    # 与投机解码互斥（被拒 draft 的分数残留会污染排序键）。
    kv_eviction_budget_tokens: int | None = None
    # 近期窗口：保护最近 W 个已封闭块。默认 32（对应 32*16=512 token），延续
    # block_size=256 时代"保护最近约 512 token"的语义；不是"保护最近 2 个块"这个
    # 块数语义——后者在 16 粒度下只等价 32 token，保护强度形同虚设。
    # 见 .superpowers/specs/2026-07-28-kvcache-block-size-16-design.md §4.4。
    kv_eviction_recent_window: int = 32
    kv_eviction_protect_sink: bool = True  # 沉没块保护（消融开关，论文无此项）
    # 受害者选择："score"（范数比最低，本设计）| "oldest"（最旧候选，
    # 配合 protect_sink 组成滑动窗口 / StreamingLLM 块级等价两条对照基线）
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
    # INT8 producer-fused quantization backend. Default keeps existing reproducible Triton
    # execution; ``cuda`` is opt-in and never selected as an availability fallback.
    w8a8_int8_producer_backend: str = "triton"
    w8a8_execution_profile: "W8A8ExecutionProfile | None" = field(
        init=False, default=None, repr=False
    )
    # FP8 GEMM 后端选择（仅 quantization="w8a8_fp8" 时生效，见 spec §6）：
    #   "auto_probe"       实测两个后端在本层真实 (N,K) 形状/代表性 M 上的吞吐后选路
    #   "scaled_mm"        强制走 torch._scaled_mm（后端 A，仅验证过 bf16 输出）
    #   "triton_epilogue"  强制走自研 Triton 融合尾声（后端 B）
    # auto_probe 之外无隐式回退：显式选中的后端不可用（如 scaled_mm 撞上 fp16 输出的
    # 已知数值缺陷）会直接报错，不会静默换路径。
    w8a8_fp8_gemm_backend: str = "auto_probe"
    # 投机解码。speculative=False 时行为与非投机完全一致。
    speculative: bool = False
    # draft 提案方法。"ngram" 是纯 CPU 的 prompt-lookup；"eagle3" 是引擎集成版
    # （scheduler 只预留槽位，真实 draft 在 ModelRunner.run_speculative 里用目标
    # 前向的融合特征算出，见 .superpowers/specs/2026-08-19-eagle3-stage-b-*.md）。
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

    def __post_init__(self):
        assert os.path.isdir(self.model)
        # 2 的幂且 >= 16：16 是 vLLM 上游默认粒度与 Triton tile 对齐下界，
        # 2 的幂是 BLOCK_N = min(64, block_size) 动态推导与 warp 对齐的前提。
        # 见 .superpowers/specs/2026-07-28-kvcache-block-size-16-design.md。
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
        assert self.attention_backend in ("flash_attn", "triton", "cuda")
        if self.quantization == "w8a8":
            logger.info("quantization %r 规范化为 %r", "w8a8", "w8a8_int8")
            self.quantization = "w8a8_int8"
        assert self.quantization in (None, "int8", "w4a16", "w8a8_int8", "w8a8_fp8")
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.kv_eviction_recent_window >= 0
        if self.kv_eviction_budget_tokens is not None:
            assert get_kv_quant_mode(self.kvcache_dtype) in (
                KVQuantMode.INT8_PER_TOKEN_HEAD,
                KVQuantMode.FP8_PER_TOKEN_HEAD,
            ), "驱逐分数只支持 per-token-head 8-bit KV"
            assert not self.speculative, "驱逐与投机解码互斥"
            # 决策读 rank0 的分数分片，tp>1 的跨卡聚合未实现，显式拒绝
            assert self.tensor_parallel_size == 1, "KV 驱逐仅支持 tp=1"
            assert self.kv_eviction_budget_tokens % self.kvcache_block_size == 0
            assert self.kv_eviction_budget_tokens >= self.kvcache_block_size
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
        assert self.w8a8_fp8_gemm_backend in ("auto_probe", "scaled_mm", "triton_epilogue")
        # 正式 compressed-tensors 产物只能走严格 W8A8 loader；避免调用方漏传开关后
        # 按 FP 参数构造模型，直到 copy 时才因 dtype/显存峰值失败。
        #
        # 两层判路（spec §3）：这里只用顶层 format 字符串做一次廉价预判——它只描述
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
                    "quantization='w8a8_int8'；FP8 的形状分区间派发 profile 是 Commit 6 的范围"
                    "（见 .superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md）"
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
