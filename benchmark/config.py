"""引擎基准协议：路径、臂、配对键、允许差异字段与样本门槛。

这里是「表结构」的唯一事实源。允许差异字段是刻意逐表写死的白名单而不是黑名单：
新加一个引擎旋钮时，默认行为是「两臂之间它必须相同」，需要它变化的人得显式登记，
否则一次无意的配置漂移会被当成融合收益记进 README。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

# attention 路径使用 FlashInfer；各臂的页长由协议固定，避免同时改变非目标变量。
# 路径默认启用 CUDA Graph，各表可显式覆盖。host 检查点层与 hybrid_swap 的异步传输
# 在 capture 之外排队，因此能与 graph 共存；Qwen3.5 hybrid decode 只回放精确 batch bucket，
# 其余 batch 仍 eager。
PATHS: dict[str, dict] = {
    "bf16_fp8kv": {
        "model_key": "bf16_model",
        "kwargs": {"kvcache_dtype": "fp8",
                   "kvcache_block_size": 16, "enforce_eager": False},
    },
    "bf16_fp16kv": {
        "model_key": "bf16_model",
        "kwargs": {"kvcache_dtype": "bf16",
                   "kvcache_block_size": 256,
                   "enforce_eager": False},
    },
    "w8a8_fp16kv": {
        "model_key": "fp8_model",
        "kwargs": {"quantization": "w8a8_fp8", "kvcache_dtype": "bf16",
                   "kvcache_block_size": 256,
                   "enforce_eager": False},
    },
    "w8a8_fp8kv": {
        "model_key": "fp8_model",
        "kwargs": {"quantization": "w8a8_fp8", "kvcache_dtype": "fp8",
                   "kvcache_block_size": 16,
                   "enforce_eager": False},
    },
}


def fixed_backend_fields(quantization: str | None, kvcache_dtype: str) -> dict:
    """保留结果协议里的旧键；值描述固定实现，不从 recipe 回显。"""
    w8a8 = quantization == "w8a8_fp8"
    fp8_kv = kvcache_dtype in ("fp8", "fp8_per_token_head")
    return {
        "attention_backend": "flashinfer",
        "operator_backend": "cutlass",  # 历史预设名，不表示 GEMM 实现。
        "quantized_prefill_backend": "flashinfer" if fp8_kv else "auto",
        "decode_qkv_preprocess_backend": "cuda",
        "gdn_decode_frontend_backend": "cuda",
        "gdn_prefill_core_backend": "flashinfer",
        "w8a8_fp8_producer_backend": "cuda" if w8a8 else None,
        "w8a8_fp8_gemm_backend": "cute" if w8a8 else None,
    }


def engine_config_kwargs(kwargs: dict) -> dict:
    """迁移旧 recipe 的固定选项与 GDN 状态精度；不同路径不能静默换跑。"""
    out = dict(kwargs)
    fixed = fixed_backend_fields(out.get("quantization"), out.get("kvcache_dtype", "bf16"))
    aliases = {"operator_backend": "cuda", "gdn_decode_frontend_backend": "auto",
               "decode_qkv_preprocess_backend": "auto",
               "quantized_prefill_backend": "auto", "w8a8_fp8_producer_backend": None,
               "w8a8_fp8_gemm_backend": None, "attention_backend": None}
    for name, expected in fixed.items():
        if name in out:
            requested = out.pop(name)
            if requested != expected and not (name in aliases and requested == aliases[name]):
                raise ValueError(f"旧 recipe 的 {name}={requested!r} 与固定实现 {expected!r} 不等价")
    active = out.pop("hybrid_state_active_dtype", None)
    checkpoint = out.pop("hybrid_state_checkpoint_dtype", None)
    if active is not None or checkpoint is not None:
        dtype = out.get("gdn_state_dtype", "bf16")
        prefix = out.get("enable_prefix_cache", True)
        # 关闭 prefix 时，旧 fp32 checkpoint 只是占位，未分配此格式。
        old_checkpoint = dtype if prefix else "fp32"
        if dtype != "bf16" or active not in (None, dtype) or checkpoint not in (None, old_checkpoint):
            raise ValueError("旧 GDN recipe 的状态格式不可等价迁移；请在其原版本复现")
        out["gdn_state_dtype"] = dtype
    return out


# Table 1 与 Table A 都不研究 prefix reuse，必须显式关闭；依赖 Config 默认值会让两表
# 静默跑在 `enable_prefix_cache=True`，与冻结协议不符。Table 2 在自己的臂定义里重新开启。
_FUSION_OFF = {"w8a8_producer_fusion": False,
               "enable_prefix_cache": False}
# 最终 FP8 stack 融合全开，含 decode core。
_FUSION_ON = {"gdn_decode_core_backend": "cuda",
              "w8a8_producer_fusion": True, "enable_prefix_cache": False}

# TableSpec 保留结果解析所需的臂身份；可执行臂只比较 CUDA core 上的 producer 融合。
FUSION_ARMS: dict[str, dict] = {
    "core_only": {"path": "w8a8_fp8kv", "gdn_decode_core_backend": "cuda", "w8a8_producer_fusion": False,
                  "enable_prefix_cache": False},
    "core_producer": {"path": "w8a8_fp8kv", **_FUSION_ON},
}

# 容量/PPL 默认关闭 producer 融合，GDN 使用 CUDA core。
# BF16 档不写 `w8a8_producer_fusion`——没有 W8A8 时显式传 False 会被 Config 拒绝。
QUANT_ARMS: dict[str, dict] = {
    "bf16_fp16kv": {"path": "bf16_fp16kv", "enable_prefix_cache": False},
    "w8a8_fp16kv": {"path": "w8a8_fp16kv", **_FUSION_OFF},
    "w8a8_fp8kv": {"path": "w8a8_fp8kv", **_FUSION_OFF},
}

# Table A 的 TPOT 使用生产融合栈重测。BF16 没有 producer fusion，但仍开启 GDN
# frontend；两个 W8A8 档同时开启 GDN frontend 和 producer fusion。
QUANT_TPOT_ARMS: dict[str, dict] = {
    "bf16_fp16kv": {"path": "bf16_fp16kv", "enable_prefix_cache": False},
    "w8a8_fp16kv": {"path": "w8a8_fp16kv", **_FUSION_ON},
    "w8a8_fp8kv": {"path": "w8a8_fp8kv", **_FUSION_ON},
}

# Tables 1/2/3 共用的最终 FP8 stack（融合全开）；Table 2/3 在它之上只改自己的目标轴。
FINAL_FP8_STACK = {"path": "w8a8_fp8kv", **_FUSION_ON}

MTP_FIELDS = ("speculative_method", "num_speculative_tokens", "mtp_model", "mtp_draft_cuda_graph",
              "mtp_draft_head_quantization", "mtp_draft_head_backend",
              "gdn_verify_core_backend")

QWEN35_PRODUCER_FIELDS = (
    "qwen35_qk_norm_rope_backend", "qwen35_final_rmsnorm_backend", "gdn_prefill_gate_backend",
)

# 每格结果里必须回填的真实 Config 字段。少一个都会让「这格到底跑的什么」答不上来。
RESOLVED_CONFIG_FIELDS = (
    "model", "quantization", "kvcache_dtype",
    "kvcache_block_size", "gdn_decode_core_backend",
    "w8a8_producer_fusion",
    "enforce_eager",
    "enable_prefix_cache", "max_model_len", "max_num_batched_tokens", "max_num_seqs",
    "gpu_memory_utilization", "num_kvcache_blocks", "preemption_recovery", "preemption_watermark",
    "gdn_state_dtype", "hybrid_state_materialization",
    *QWEN35_PRODUCER_FIELDS,
)

_FUSION_FIELDS = frozenset({
    "gdn_decode_frontend_backend", "gdn_decode_core_backend", "w8a8_producer_fusion",
    "w8a8_fp8_producer_backend",
})
# 各量化臂固定成组比较这些字段，因此 Table A 的结论只能落在整条路径上。
# quantized_prefill_backend 的 auto 只在量化 KV 上
# 解析为 flashinfer，原精度 KV 恒为 auto，同样随 KV 路径变化。
_PATH_FIELDS = frozenset({
    "model", "quantization", "kvcache_dtype", "attention_backend", "kvcache_block_size",
    "w8a8_fp8_producer_backend", "w8a8_fp8_gemm_backend", "w8a8_producer_fusion",
    "num_kvcache_blocks", "quantized_prefill_backend",
})
_HOST_CHECKPOINT_FIELDS = frozenset({
    "hybrid_state_host_bytes", "hybrid_state_host_lookup", "hybrid_state_host_staging_slots",
})


@dataclass(frozen=True, slots=True)
class TableSpec:
    """一张表（或一个子协议）的统计契约。

    `statistic` 决定 headline 怎么算：`reduction` 是逐对降幅的中位数，`ratio` 是逐对
    比值的中位数，`absolute` 只汇总绝对量。三者都先配对再取中位数——先各取中位数再
    相除会丢掉组内配对关系，在组间波动大时给出完全不同的答案。
    """

    name: str
    arms: tuple[str, ...]
    baseline_arm: str
    pair_keys: tuple[str, ...]
    value_key: str
    statistic: str
    allowed_diff_fields: frozenset[str]
    min_pairs: int
    # 必须拿到相同实际 KV 容量的臂组。用于 `num_kvcache_blocks` 允许跨方案不同、
    # 但同一方案内部不许有人偷偷多拿预算的情况（Table 2 的 sync/async 就是这样：
    # 它们与 gpu_only 的容量差是方案的真实成本，彼此之间的差则是不公平对照）。
    capacity_equal_arms: tuple[tuple[str, ...], ...] = ()
    # decode 表（table1 / tableA_tpot）要求出现的并发档；summary 用它校验并渲染列。
    concurrencies: tuple[int, ...] = (1, 8)
    # 压力表是否以「测量段出现抢占」为有效前提。人为压力档必须打出抢占；真实负载档
    # （例如 ServeGen 推理负载）是否抢占本身就是结果，零抢占只提示不否决。
    require_preemption: bool = True


TABLES: dict[str, TableSpec] = {
    "table1": TableSpec(
        name="table1",
        arms=("baseline", "core_only", "producer_only", "core_producer"),
        baseline_arm="baseline",
        pair_keys=("group", "concurrency"),
        value_key="tpot_s",
        statistic="reduction",
        allowed_diff_fields=_FUSION_FIELDS,
        min_pairs=5,
        # 并发 16 是 core 的主要收益区（T0b：B≥16 起 gather/scatter 各 100–300 µs/层），
        # 1/8 保留作不回归对照。
        concurrencies=(1, 8, 16),
    ),
    "table2": TableSpec(
        name="table2",
        # 绝对基线 + GPU-only + 生产异步 host tier；配对统计仍以 gpu_only 为基线。
        arms=("no_prefix", "gpu_only", "host_async"),
        baseline_arm="gpu_only",
        pair_keys=("scenario", "seed"),
        value_key="ttft_p95_s",
        statistic="reduction",
        # 各臂在 frozen 配置中显式钉同一个 num_kvcache_blocks；因此不能把它列为允许差异，
        # comparability 必须用 resolved 值逐 (scenario, seed) 验证实际 KV 容量相同。
        # no_prefix 没有 checkpoint，materialization 可不同；旧结果还记录独立 checkpoint dtype。
        # 两个 checkpoint 臂的一致性仍由 summary 按场景核对。
        allowed_diff_fields=_HOST_CHECKPOINT_FIELDS | {
            "enable_prefix_cache", "hybrid_state_checkpoint_dtype", "hybrid_state_materialization"},
        min_pairs=6,
    ),
    "table3_pressure": TableSpec(
        name="table3_pressure",
        # 恢复方式 × 水位的 2×2；同一场景（offered rate）下四臂共用请求序列、到达时刻与 KV 块数。
        arms=("recompute", "recompute_watermark", "hybrid_swap", "hybrid_swap_watermark"),
        baseline_arm="recompute",
        pair_keys=("scenario", "seed"),
        value_key="e2e_p95_s",
        statistic="reduction",
        allowed_diff_fields=frozenset({"preemption_recovery", "preemption_watermark",
                                       "hybrid_swap_host_bytes", "hybrid_swap_max_checkpoints"}),
        min_pairs=3,
        capacity_equal_arms=(("recompute", "recompute_watermark", "hybrid_swap",
                              "hybrid_swap_watermark"),),
    ),
    "tableA_tpot": TableSpec(
        name="tableA_tpot",
        arms=("bf16_fp16kv", "w8a8_fp16kv", "w8a8_fp8kv"),
        baseline_arm="bf16_fp16kv",
        pair_keys=("group", "concurrency"),
        value_key="tpot_s",
        statistic="ratio",
        allowed_diff_fields=_PATH_FIELDS,
        min_pairs=5,
    ),
    "tableA_capacity": TableSpec(
        name="tableA_capacity",
        arms=("bf16_fp16kv", "w8a8_fp16kv", "w8a8_fp8kv"),
        baseline_arm="bf16_fp16kv",
        pair_keys=("group",),
        value_key="kv_tokens_capacity",
        statistic="ratio",
        allowed_diff_fields=_PATH_FIELDS,
        min_pairs=3,
    ),
    "tableA_ppl": TableSpec(
        name="tableA_ppl",
        arms=("bf16_fp16kv", "w8a8_fp16kv", "w8a8_fp8kv"),
        baseline_arm="bf16_fp16kv",
        pair_keys=("group",),
        value_key="ppl",
        statistic="ratio",
        allowed_diff_fields=_PATH_FIELDS,
        min_pairs=1,
    ),
}


def table_spec(table: str, matrix: dict | None = None) -> TableSpec:
    """按冻结矩阵选择已有臂与并发档，保留原有比较契约和样本量提示门槛。"""
    spec = TABLES[table]
    matrix = matrix or {}
    if matrix.get("arm_set") == "mtp_capacity" and table == "tableA_capacity":
        spec = replace(spec, arms=tuple(ARM_SETS[table]["mtp_capacity"]), baseline_arm="bf16_fp8kv")
    # 基线必须属于本表已知臂；可执行的 producer 消融显式选择 core_only。
    # 未提供覆盖值时沿用 TableSpec，以保持已有结果的解析契约。
    baseline = matrix.get("baseline_arm", spec.baseline_arm)
    if baseline not in spec.arms:
        raise ValueError(f"{table}.baseline_arm={baseline!r} 不是本表的臂 {spec.arms}")
    spec = replace(spec, baseline_arm=baseline)
    arms = matrix.get("arms", list(spec.arms))
    if (not isinstance(arms, list) or not arms or any(not isinstance(a, str) for a in arms)
            or len(set(arms)) != len(arms) or not set(arms) <= set(spec.arms)
            or spec.baseline_arm not in arms):
        raise ValueError(f"{table}.arms 必须是保留基线臂的非空、无重复子集")
    concurrency = matrix.get("concurrency", list(spec.concurrencies))
    if (not isinstance(concurrency, list) or not concurrency
            or any(type(c) is not int or c < 1 for c in concurrency)
            or len(set(concurrency)) != len(concurrency)):
        raise ValueError(f"{table}.concurrency 必须是无重复的正整数列表")
    # common：同组臂钉到相同 KV，只比较恢复机制；natural：各臂用各自自然容量，功能自身的
    # 显存成本（如 swap staging）计入结果，回答「同样资源预算下启用该功能的服务表现」。
    policy = matrix.get("capacity_policy", "common")
    if policy not in ("common", "natural"):
        raise ValueError(f"{table}.capacity_policy 只能是 common 或 natural，实际 {policy!r}")
    require_preemption = matrix.get("require_preemption", spec.require_preemption)
    if not isinstance(require_preemption, bool):
        raise ValueError(f"{table}.require_preemption 必须是布尔值")
    equal_arms = () if policy == "natural" else tuple(
        tuple(a for a in group if a in arms) for group in spec.capacity_equal_arms)
    allowed = spec.allowed_diff_fields | ({"num_kvcache_blocks"} if policy == "natural" else set())
    return replace(spec, arms=tuple(arms), concurrencies=tuple(sorted(concurrency)),
                   capacity_equal_arms=tuple(group for group in equal_arms if len(group) > 1),
                   require_preemption=require_preemption, allowed_diff_fields=frozenset(allowed))


# Table 2 的生产前缀复用对照。host 层字节预算由配置的 `engine_overrides` 给出；
# gpu_only 的 0 必须由臂自己声明，否则表级默认会把这一档也开成 host 层。
PREFIX_ARMS: dict[str, dict] = {
    # 不开 prefix cache 的绝对基线：没有它，只能看出 host 层相对 GPU-only 的增量。
    "no_prefix": {**FINAL_FP8_STACK, "enable_prefix_cache": False, "enforce_eager": False,
                  "hybrid_state_host_bytes": 0},
    "gpu_only": {**FINAL_FP8_STACK, "enable_prefix_cache": True, "enforce_eager": False,
                 "hybrid_state_host_bytes": 0},
    "host_async": {**FINAL_FP8_STACK, "enable_prefix_cache": True, "enforce_eager": False,
                   "hybrid_state_host_sync_restore": False},
}

# Table 3 主表：自然压力下的恢复方式 × 水位。prefix cache 关闭，压力只来自钉小的 KV 块数；
# recompute 下水位只作用于准入余量，提前换出只存在于 hybrid_swap。
PRESSURE_ARMS: dict[str, dict] = {
    "recompute": {**FINAL_FP8_STACK, "enforce_eager": False,
                  "preemption_recovery": "recompute", "preemption_watermark": False},
    "recompute_watermark": {**FINAL_FP8_STACK, "enforce_eager": False,
                            "preemption_recovery": "recompute", "preemption_watermark": True},
    "hybrid_swap": {**FINAL_FP8_STACK, "enforce_eager": False,
                    "preemption_recovery": "hybrid_swap", "preemption_watermark": False},
    "hybrid_swap_watermark": {**FINAL_FP8_STACK, "enforce_eager": False,
                              "preemption_recovery": "hybrid_swap", "preemption_watermark": True},
}

# 表 → 可执行臂定义。
ARM_TABLES: dict[str, dict[str, dict]] = {
    "table1": FUSION_ARMS,
    "table2": PREFIX_ARMS,
    "table3_pressure": PRESSURE_ARMS,
    "tableA_tpot": QUANT_TPOT_ARMS,
    "tableA_capacity": QUANT_ARMS,
    "tableA_ppl": QUANT_ARMS,
}

# 冻结矩阵用 `arm_set` 显式换用的另一套臂定义；未声明时沿用 ARM_TABLES，历史批次不受影响。
# PPL 的 production 集与 Table A TPOT 同为生产融合栈，用于验证最终部署路径而非无融合路径。
ARM_SETS: dict[str, dict[str, dict[str, dict]]] = {
    "tableA_capacity": {"mtp_capacity": {
        "bf16_fp8kv": {"path": "bf16_fp8kv", "enable_prefix_cache": False},
        "w8a8_fp8kv": {"path": "w8a8_fp8kv", **_FUSION_ON},
    }},
    "tableA_ppl": {"production": QUANT_TPOT_ARMS},
}


def arm_definitions(table: str, arm_set: str | None = None) -> dict[str, dict] | None:
    """返回表的臂定义；`arm_set` 未登记时报错，不静默回落到默认集。"""
    if arm_set is None:
        return ARM_TABLES.get(table)
    sets = ARM_SETS.get(table, {})
    if arm_set not in sets:
        raise ValueError(f"{table} 没有登记 arm_set={arm_set!r}；可用：{sorted(sets)}")
    return sets[arm_set]


# 稳态 decode 用的合成 prompt。放在这里而不是 worker 里，是因为编排侧要在不启动引擎的
# 前提下算出这批数据的指纹——`protocol` 把 dataset_fingerprint 列为正式结果的必需项，
# 合成 token 同样是「实际喂进模型的样本」，没有指纹的运行只能算探索性结果。
SYNTHETIC_VOCAB_MODULUS = 30000


def synthetic_prompt_tokens(concurrency: int, prompt_len: int) -> list[list[int]]:
    """确定性合成 prompt：第 i 条第 step 位为 (i*131 + step) % 30000。

    131 与 30000 互质，保证同一条序列内不出现短周期重复；条间偏移不同，避免各条
    prompt 完全相同而让前缀复用或 kernel cache 意外生效。
    """
    return [
        [(index * 131 + step) % SYNTHETIC_VOCAB_MODULUS for step in range(prompt_len)]
        for index in range(concurrency)
    ]


# 用合成 prompt 的表；其它表的数据指纹由各自的 worker 在读完真实语料后给出。
SYNTHETIC_PROMPT_TABLES = ("table1", "tableA_tpot")
