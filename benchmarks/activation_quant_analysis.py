"""Task 1：W/A 误差归因与激活画像。

要回答的问题只有一个：朴素 W8A8 相对 FP 的掉点，到底来自权重量化还是激活量化。
在答案出来之前，Stage 3 不允许开始 SmoothQuant（Task 3）或 producer fusion（Task 6）——
方向选错时，后面每一个 kernel 都是在给错误的矛盾做优化。

方法：四路 fake-quant 对照，全部用 FP GEMM，排除真实 INT8 kernel 的数值差异。

    fp16        W FP / A FP        基准（Qwen3-4B 源 dtype 实为 BF16，case 名沿用手册口径）
    w8a16_fake  W8 反量化 / A FP   隔离 W 误差
    w16a8_fake  W FP / A8 反量化   隔离 A 误差
    w8a8_fake   两者都做           对照真实 INT8 路径

四路各起一个子进程（nano-vllm 用全局 process group 和固定共享内存名，一个进程只能建
一个 LLM），沿用 `benchmarks/stage1_baseline.py` 的单行 JSON 协议。

逐层误差在 fp16 子进程里以"探针"方式测：同一份真实 FP 输入 x 与真实 FP 权重 W 同时算
出四种组合的输出并两两对照。这样做的原因是显存——12GB 卡上放不下 Qwen3-4B 的第二份 FP
权重副本，跨进程对照层输出更是无从谈起；探针只需要一份临时的 fake 权重，用完即弃。

用法：
    python -m benchmarks.activation_quant_analysis --config configs/benchmarks/stage3-w8a8.json

结果事实源是 JSONL；Markdown 由本脚本从同一份 JSONL 生成，不手写。
退出码 0 表示"A 误差主导、Task 3 解锁"，1 表示决策门判定应当暂停算法实施。
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from benchmarks.protocol import (
    RESULT_PREFIX,
    STAGE3_CONFIG_PATH,
    RunManifest,
    build_run_manifest,
    fingerprint_dataset,
    load_benchmark_config,
    resolve_model_path,
    write_json_atomic,
    write_jsonl_atomic,
)
from myvllm.layers.quant import quant_per_channel, quant_per_token_reference
from myvllm.quant.artifact import QuantConfigError, load_json_object

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RESULT_DIR = _REPO_ROOT / "docs" / "superpowers" / "results"
_DATA_DIR = _RESULT_DIR / "data" / "stage3"
_SAMPLE_TEXT_PATH = Path(__file__).resolve().parent / "wikitext_sample.txt"
_DATASET_CACHE_DIR = _REPO_ROOT / "cache"

# 结果事实源的文件名：写入端与 --report-only 共用同一组常量
_CASES_FILENAME = "activation-attribution-cases.jsonl"
_LAYERS_FILENAME = "activation-attribution-layers.jsonl"
_MANIFEST_FILENAME = "activation-attribution-run-manifest.json"

# 四个 case -> (是否 fake-quant 权重, 是否 fake-quant 激活)
CASES: dict[str, tuple[bool, bool]] = {
    "fp16": (False, False),
    "w8a16_fake": (True, False),
    "w16a8_fake": (False, True),
    "w8a8_fake": (True, True),
}

# 只有 fp16 那一路的权重是真实 FP，逐层探针必须在它里面跑
PROFILE_CASE = "fp16"
PROBE_CASES = ("w8a16_fake", "w16a8_fake", "w8a8_fake")

PROJECTIONS = ("qkv", "o", "gate_up", "down")

# 运行时模块路径 -> projection 名。按 (父组件, 模块名) 两级精确匹配，不做子串匹配。
_PROJECTION_BY_PATH = {
    ("self_attn", "qkv_proj"): "qkv",
    ("self_attn", "o_proj"): "o",
    ("mlp", "gate_up_proj"): "gate_up",
    ("mlp", "down_proj"): "down",
}

# 子进程协议
_CHILD_FLAG = "ATTRIBUTION_CHILD"
_CHILD_CASE = "ATTRIBUTION_CASE"
_CHILD_MODEL = "ATTRIBUTION_MODEL"
_CHILD_SEED = "ATTRIBUTION_SEED"
_CHILD_PROBE_SAMPLES = "ATTRIBUTION_PROBE_SAMPLES"

# 12GB 卡上 Qwen3-4B(BF16) 权重约 7.5GB，桌面进程还常驻 2GB 出头，可用余量非常薄。
# 利用率沿用 Stage 1 的 0.95：再低会让 KV cache 预算直接变成负数（`allocate_kv_cache()`
# 的 `num_kvcache_blocks > 0` 断言会当场失败）。上下文压到 1024，让 warmup 只做一次
# 512 token 的 prefill——那正是归因实际跑的形状，不必为更长的序列预留峰值。
_GPU_MEMORY_UTILIZATION = 0.95
_MAX_MODEL_LEN = 1024
_MAX_NUM_BATCHED_TOKENS = 512

# 探针在输出通道维分块。不分块的话，gate_up 的 [19456,2560] 权重做一次反量化，光 FP32
# 中间量就要 0.4GB，而利用率 0.95 之下根本没有这个余量。误差指标全是可分解的求和/取最大，
# 分块只改变求和顺序与 GEMM 的 N，结果在浮点误差内一致（相对偏差实测 <1e-5，由
# `test_probe_module_errors_is_block_size_invariant` 钉死量级）。
_PROBE_BLOCK_N = 1024

# PPL 的 logits 也要分块：Qwen3-4B 的 vocab 是 151936，(512, 151936) 的 FP32 副本约 300MB，
# 再加一份 log_softmax 输出就能把加载完模型后剩下的余量吃干净。
_NLL_ROW_BLOCK = 64

# 逐层探针只在前若干个 corpus chunk 上跑：每个 chunk 都要为 144 个模块各重算一次 fake
# 权重，代价与 chunk 数成正比，而 512 token 上的逐层相对误差已经足够稳定。
_DEFAULT_PROBE_SAMPLES = 4

# 判定固定通道 outlier 时，"少数通道"取通道总数的 1%（至少 1 个）
_TOP_CHANNEL_FRACTION = 0.01
# 少数通道吃下过半 token 的 absmax，才算"固定"而非"游走"
_FIXED_CHANNEL_HIT_RATIO = 0.5
# 单边占比超过它就标记非对称 A8 候选（0 = 完全对称，1 = 完全单边）
_ASYMMETRY_THRESHOLD = 0.2


# --- fake quant 纯函数 ---------------------------------------------------------


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """per-output-channel 对称 W8 量化后立即反量化，仍以原 dtype 返回。

    直接复用生产用的 `quant_per_channel()`，包括它的 FP16 scale 契约与下界处理：
    归因要衡量的是"正式 artifact 那条路的权重误差"，自己另写一份公式只会量出一个
    不存在的路径的误差。反量化在 FP32 上做，避免 int8×fp16 的乘法本身引入额外误差。
    """
    w_q, scale = quant_per_channel(w)
    return (w_q.to(torch.float32) * scale.to(torch.float32)[:, None]).to(w.dtype)


def fake_quant_activation_per_token(x: torch.Tensor) -> torch.Tensor:
    """per-token 对称 A8 量化后立即反量化，仍以原 dtype 返回。

    复用 `quant_per_token_reference()`（FP32 参考实现，且 CPU 可跑），而不是 Triton
    热路径：归因跑在 hook 里，要的是数值定义而不是吞吐，且本模块的纯函数层必须能在
    没有 CUDA 的机器上被测试。两者的量化值最多差 1 LSB，已由 Task 2 的用例钉死。
    """
    x_q, scale = quant_per_token_reference(x)
    return (x_q.to(torch.float32) * scale[..., None]).to(x.dtype)


# --- 模块识别 ------------------------------------------------------------------


def parse_quant_linear_name(name: str) -> tuple[int, str] | None:
    """把运行时模块路径解析成 `(layer_id, projection)`，不匹配时返回 None。

    只认 `model.layers.<i>.{self_attn|mlp}.<proj>` 这一种完整五段路径。刻意不复用
    loader 里 `if k in param_target` 那种子串判断：`qkv_proj` 是 `qkv_proj_extra` 的
    子串，靠子串识别的映射一旦模型结构变化就会静默错配到别的模块上。
    """
    parts = name.split(".")
    if len(parts) != 5:
        return None
    if parts[0] != "model" or parts[1] != "layers":
        return None
    if not (parts[2].isascii() and parts[2].isdigit()):
        return None
    projection = _PROJECTION_BY_PATH.get((parts[3], parts[4]))
    if projection is None:
        return None
    return int(parts[2]), projection


def collect_quant_linears(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """按 `(layer_id, projection)` 收集所有可量化 Linear，顺序稳定（层号、projection）。

    双重判据：路径能解析成四类 projection，且模块自身声明 `quantizable`。少任何一个
    都可能把 `lm_head`（不量化）或未来新增的非量化投影拖进统计。
    """
    found = []
    for name, module in model.named_modules():
        parsed = parse_quant_linear_name(name)
        if parsed is None or not getattr(module, "quantizable", False):
            continue
        found.append((parsed[0], parsed[1], module))
    found.sort(key=lambda item: (item[0], PROJECTIONS.index(item[1])))
    return found


def apply_weight_fake_quant(model: nn.Module) -> int:
    """就地把可量化 Linear 的权重换成 W8 反量化结果，返回处理的模块数。

    就地覆盖而不是保留副本：Qwen3-4B 在 12GB 卡上放不下第二份 FP 权重。逐层误差改由
    fp16 那一路的探针提供。
    """
    count = 0
    with torch.no_grad():
        for _layer_id, _projection, module in collect_quant_linears(model):
            module.weight.data.copy_(fake_quant_weight_per_channel(module.weight.data))
            count += 1
    return count


def register_activation_fake_quant(model: nn.Module) -> list[Any]:
    """给每个可量化 Linear 挂输入 fake-quant 的 pre-hook，返回句柄列表。

    改的是 hook 返回的入参，权重一律不碰——W/A 归因的全部前提就是这两者互不污染。
    """

    def hook(_module, args):
        return (fake_quant_activation_per_token(args[0]),) + tuple(args[1:])

    return [
        module.register_forward_pre_hook(hook)
        for _layer_id, _projection, module in collect_quant_linears(model)
    ]


# --- 激活统计 ------------------------------------------------------------------


@dataclass
class ActivationStats:
    """单个 Linear 输入激活的聚合画像。

    只存聚合量，不存整段激活：Qwen3-4B 一次 512 token 的 prefill，光 down_proj 的输入
    就有 512×9728 个元素，36 层留全量等于把显存当磁盘用。这里每个模块的常驻开销是
    4 个长度 K 的向量加一串逐 token 标量。
    """

    layer_id: int
    projection: str
    k: int
    channel_absmax: torch.Tensor
    channel_pos_max: torch.Tensor
    channel_neg_min: torch.Tensor
    channel_argmax_hits: torch.Tensor
    token_absmax: list[torch.Tensor] = field(default_factory=list)
    token_count: int = 0


def new_activation_stats(
    layer_id: int, projection: str, k: int, device: torch.device | str = "cpu"
) -> ActivationStats:
    """建一个空统计器。有符号极值初始化为 ±inf，保证第一次更新就是真实值。"""
    return ActivationStats(
        layer_id=layer_id,
        projection=projection,
        k=k,
        channel_absmax=torch.zeros(k, dtype=torch.float32, device=device),
        channel_pos_max=torch.full((k,), -math.inf, dtype=torch.float32, device=device),
        channel_neg_min=torch.full((k,), math.inf, dtype=torch.float32, device=device),
        channel_argmax_hits=torch.zeros(k, dtype=torch.int64, device=device),
    )


def update_activation_stats(stats: ActivationStats, x: torch.Tensor) -> None:
    """用一批激活更新统计。前导维一律展平成 token 维。

    `channel_argmax_hits` 是区分"固定通道 outlier"与"瞬时 token 峰值"的关键：只看
    absmax 的话两者都表现为一个大数，只有统计"每个 token 的最大值落在哪个通道"才能
    看出离群是钉在某几列上，还是在通道维上随机游走。
    """
    flat = x.detach().reshape(-1, stats.k).to(torch.float32)
    magnitude = flat.abs()
    stats.channel_absmax = torch.maximum(stats.channel_absmax, magnitude.amax(dim=0))
    stats.channel_pos_max = torch.maximum(stats.channel_pos_max, flat.amax(dim=0))
    stats.channel_neg_min = torch.minimum(stats.channel_neg_min, flat.amin(dim=0))
    stats.channel_argmax_hits += torch.bincount(
        magnitude.argmax(dim=1), minlength=stats.k
    )
    stats.token_absmax.append(magnitude.amax(dim=1).cpu())
    stats.token_count += flat.shape[0]


def _safe_ratio(numerator: float, denominator: float) -> float:
    """比值的退化保护：分母为 0（全零激活）时返回 0，绝不让 inf/NaN 进结果文件。"""
    if denominator <= 0.0 or not math.isfinite(denominator):
        return 0.0
    value = numerator / denominator
    return value if math.isfinite(value) else 0.0


def summarize_activation_stats(
    stats: ActivationStats, heavy_tail_sigma: float
) -> dict[str, float]:
    """把统计器压成一组标量指标。所有返回值保证有限。

    指标定义（写死在这里，报告里的每个数字都可回溯到这段代码）：

        channel_max_median     通道 absmax 的中位数，"典型通道有多大"
        token_max_median       token absmax 的中位数，"典型 token 有多大"
        channel_concentration  通道 absmax 的 最大/中位，越大越像固定列离群
        token_concentration    token absmax 的 最大/中位，越大越像瞬时行尖峰
        heavy_tail_ratio       absmax 超过 sigma × 中位数的通道占比
        top_channel_hit_ratio  最热的 1% 通道吃下了多少比例 token 的 absmax
        asymmetry              逐通道 (正峰+负谷)/(正峰-负谷) 的中位数，∈[-1,1]
    """
    if stats.token_count == 0:
        raise ValueError(
            f"layer {stats.layer_id} 的 {stats.projection} 没有采到任何 token，无法统计"
        )
    channel_absmax = stats.channel_absmax.detach().to("cpu", torch.float32)
    token_absmax = torch.cat(stats.token_absmax).to(torch.float32)
    hits = stats.channel_argmax_hits.detach().to("cpu", torch.float32)

    channel_median = float(channel_absmax.median())
    token_median = float(token_absmax.median())

    top_n = max(1, math.ceil(_TOP_CHANNEL_FRACTION * stats.k))
    top_hits = float(hits.sort(descending=True).values[:top_n].sum())

    positive = stats.channel_pos_max.detach().to("cpu", torch.float32).clamp(min=0.0)
    negative = stats.channel_neg_min.detach().to("cpu", torch.float32).clamp(max=0.0)
    span = positive - negative
    active = span > 0
    asymmetry = (
        float(((positive + negative)[active] / span[active]).median())
        if bool(active.any())
        else 0.0
    )

    return {
        "channel_max_median": channel_median,
        "token_max_median": token_median,
        "channel_max": float(channel_absmax.max()),
        "token_max": float(token_absmax.max()),
        "channel_concentration": _safe_ratio(
            float(channel_absmax.max()), channel_median
        ),
        "token_concentration": _safe_ratio(float(token_absmax.max()), token_median),
        "heavy_tail_ratio": float(
            (channel_absmax > heavy_tail_sigma * channel_median)
            .to(torch.float32)
            .mean()
        ),
        "top_channel_hit_ratio": _safe_ratio(top_hits, float(hits.sum())),
        "asymmetry": asymmetry,
    }


@dataclass(frozen=True)
class OutlierDecision:
    """激活画像的分类结论，直接对应手册 §6.4 的四条决策分支。"""

    pattern: str
    channel_concentration: float
    token_concentration: float
    top_channel_hit_ratio: float
    heavy_tail_ratio: float
    asymmetry: float
    asymmetric_candidate: bool
    recommendation: str

    def to_json(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def classify_outlier_pattern(
    stats: ActivationStats, heavy_tail_sigma: float = 6.0
) -> OutlierDecision:
    """把激活画像判成 `fixed_channel` / `transient_token` / `mild`。

    判定顺序不可调换：固定通道离群同时会把通道集中度和 token 集中度都拉高，只有先用
    "少数通道吃下过半 token absmax"把它摘出来，剩下的高 token 集中度才真的是瞬时尖峰。
    """
    summary = summarize_activation_stats(stats, heavy_tail_sigma)
    fixed = (
        summary["channel_concentration"] >= heavy_tail_sigma
        and summary["top_channel_hit_ratio"] >= _FIXED_CHANNEL_HIT_RATIO
    )
    transient = summary["token_concentration"] >= heavy_tail_sigma
    if fixed:
        pattern = "fixed_channel"
        recommendation = "固定通道离群：SmoothQuant 离线迁移优先（Task 3）"
    elif transient:
        pattern = "transient_token"
        recommendation = "瞬时 token 尖峰：记为逐层 clip ratio 候选，不改在线量化形式"
    else:
        pattern = "mild"
        recommendation = (
            "无显著离群：不做算法复杂化，收益应来自 kernel 与 producer fusion"
        )

    asymmetric = abs(summary["asymmetry"]) >= _ASYMMETRY_THRESHOLD
    if asymmetric:
        recommendation += "；分布明显偏斜，记为非对称 A8 候选（本阶段不实现）"

    return OutlierDecision(
        pattern=pattern,
        channel_concentration=summary["channel_concentration"],
        token_concentration=summary["token_concentration"],
        top_channel_hit_ratio=summary["top_channel_hit_ratio"],
        heavy_tail_ratio=summary["heavy_tail_ratio"],
        asymmetry=summary["asymmetry"],
        asymmetric_candidate=asymmetric,
        recommendation=recommendation,
    )


# --- 逐层输出误差 --------------------------------------------------------------


@dataclass
class ProjectionError:
    """逐层输出误差的可分块累加器：多次 forward 的结果等于一次性整体计算。

    只累加标量（平方和与内积），不留张量：既省显存，也让 chunk 数量不影响结果。
    """

    sq_diff: float = 0.0
    sq_ref: float = 0.0
    dot: float = 0.0
    sq_out: float = 0.0
    max_abs: float = 0.0
    count: int = 0

    def update(self, out: torch.Tensor, ref: torch.Tensor) -> None:
        out32 = out.detach().to(torch.float32)
        ref32 = ref.detach().to(torch.float32)
        diff = out32 - ref32
        self.sq_diff += float(diff.pow(2).sum())
        self.sq_ref += float(ref32.pow(2).sum())
        self.sq_out += float(out32.pow(2).sum())
        self.dot += float((out32 * ref32).sum())
        self.max_abs = max(self.max_abs, float(diff.abs().max()))
        self.count += out32.numel()

    def summary(self) -> dict[str, float]:
        if self.count == 0:
            raise ValueError("ProjectionError 未累计任何样本")
        norms = math.sqrt(self.sq_out) * math.sqrt(self.sq_ref)
        return {
            "relative_l2": math.sqrt(_safe_ratio(self.sq_diff, self.sq_ref)),
            "cosine": _safe_ratio(self.dot, norms),
            "max_abs": self.max_abs,
        }


def probe_module_errors(
    x: torch.Tensor,
    weight: torch.Tensor,
    accumulators: Mapping[str, ProjectionError],
    block_n: int = _PROBE_BLOCK_N,
) -> None:
    """测一层的局部量化误差：同一份真实 (x, W)，分别换成 fake 权重/激活/两者都换。

    参照系是真实 FP 输出，所以量到的是"这一层自己注入了多少误差"，与前面各层的误差
    累积无关，因此可以跨层直接比较——这正是归因需要的口径。

    沿输出通道分块只为控制显存：误差指标都是逐元素平方和、内积与取最大，按输出列切开
    再相加与一次性算完全等价。
    """
    x_fake = fake_quant_activation_per_token(x)
    for start in range(0, weight.shape[0], block_n):
        weight_block = weight[start : start + block_n]
        reference = F.linear(x, weight_block)
        weight_fake = fake_quant_weight_per_channel(weight_block)
        accumulators["w8a16_fake"].update(F.linear(x, weight_fake), reference)
        accumulators["w16a8_fake"].update(F.linear(x_fake, weight_block), reference)
        accumulators["w8a8_fake"].update(F.linear(x_fake, weight_fake), reference)
        del weight_fake, reference


# --- 单路结果 ------------------------------------------------------------------


@dataclass(frozen=True)
class AttributionConfig:
    """一路归因运行的全部输入。字段都是可 pickle 的标量/路径，便于跨进程传递。"""

    model_path: Path
    num_samples: int
    seq_len: int
    heavy_tail_sigma: float
    seed: int
    probe_samples: int = _DEFAULT_PROBE_SAMPLES


@dataclass(frozen=True)
class AttributionResult:
    """一路归因的输出：两个口径的 PPL + 逐层明细行。"""

    case: str
    sample_ppl: float
    corpus_ppl: float
    num_chunks: int
    num_tokens: int
    dataset_fingerprint: str
    rows: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.case not in CASES:
            raise ValueError(f"未知 case {self.case!r}，支持集为 {sorted(CASES)}")
        for name in ("sample_ppl", "corpus_ppl"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(
                    f"{self.case} 的 {name} 必须是有限数值，实际是 {value!r}"
                )
        object.__setattr__(self, "rows", tuple(self.rows))

    def to_json(self) -> dict[str, Any]:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["rows"] = [dict(row) for row in self.rows]
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "AttributionResult":
        kwargs = {f.name: payload[f.name] for f in fields(cls)}
        kwargs["rows"] = tuple(dict(row) for row in kwargs["rows"])
        return cls(**kwargs)


# --- 数据 ----------------------------------------------------------------------


def load_corpus_chunks(
    tokenizer, num_samples: int, seq_len: int, split: str = "test"
) -> list[list[int]]:
    """从本地 wikitext-2 指定划分切出定长 token 块。

    默认 **test**：train 是 Task 3 的 SmoothQuant 校准集，手册 §8.3 要求校准与评估数据
    不重叠。归因与所有 PPL 评估都属于评估侧，用 test 占住这条边界；只有 Task 3 的校准
    显式传 `split="train"`。两侧共用同一个切块与指纹实现，才能保证"不重叠"这句话是
    可验证的，而不是两处各写一遍后各自漂移。
    """
    from datasets import load_dataset

    data = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split=split,
        cache_dir=str(_DATASET_CACHE_DIR),
    )
    ids = tokenizer("\n\n".join(data["text"])).input_ids
    needed = num_samples * seq_len
    if len(ids) < needed:
        raise ValueError(f"wikitext-2 test 只有 {len(ids)} 个 token，不足 {needed} 个")
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(num_samples)]


def fingerprint_chunks(chunks: list[list[int]]) -> str:
    """对实际喂进模型的 token 块求指纹。顺序与内容任一改变都换指纹。"""
    return fingerprint_dataset(
        {"index": index, "ids": ids} for index, ids in enumerate(chunks)
    )


# --- 单路执行（子进程） --------------------------------------------------------


def sequence_nll(
    logits: torch.Tensor, ids: list[int], row_block: int = _NLL_ROW_BLOCK
) -> float:
    """teacher-forced 负对数似然之和。数学上等同 eval_harness 的 PPL 公式，但按行分块。

    不直接复用 `eval_harness.compute_ppl()` 的原因是显存，不是口径：它先 `logits.float()`
    再 `log_softmax` 整块，Qwen3-4B 的 (512, 151936) 会一次要走约 600MB FP32，而 12GB 卡上
    模型加载完只剩几百 MB。分块 `cross_entropy` 把峰值压到每块几十 MB，结果不变
    （`test_sequence_nll_matches_eval_harness_formula` 对照钉死）。
    """
    target = torch.tensor(ids[1:], device=logits.device)
    # 第 t 行 logits 预测第 t+1 个 token，最后一行没有对应目标，先裁掉再分块，
    # 否则末尾那一块的行数会比目标数多一行
    predictive = logits[: target.numel()]
    total = 0.0
    for start in range(0, target.numel(), row_block):
        block = predictive[start : start + row_block].float()
        total += float(
            F.cross_entropy(block, target[start : start + row_block], reduction="sum")
        )
        del block
    return total


def _chunk_nll(llm, ids: list[int]) -> tuple[float, int]:
    """跑一段 teacher-forced 前向，返回 (负对数似然之和, 计入的 token 数)。"""
    return sequence_nll(llm.forward_logits(ids), ids), len(ids) - 1


@torch.inference_mode()
def run_attribution_case(case: str, config: AttributionConfig) -> AttributionResult:
    """跑一路归因。必须在独立子进程里调用（一个进程只能建一个 LLM）。"""
    if case not in CASES:
        raise ValueError(f"未知 case {case!r}，支持集为 {sorted(CASES)}")
    fake_weight, fake_activation = CASES[case]

    from transformers import AutoTokenizer

    from myvllm import LLM

    torch.manual_seed(config.seed)
    path = str(config.model_path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    chunks = load_corpus_chunks(tokenizer, config.num_samples, config.seq_len)

    llm = LLM(
        path,
        enforce_eager=True,
        tensor_parallel_size=1,
        quantization=None,
        gpu_memory_utilization=_GPU_MEMORY_UTILIZATION,
        max_model_len=_MAX_MODEL_LEN,
        max_num_batched_tokens=_MAX_NUM_BATCHED_TOKENS,
    )
    model = llm.model_runner.model
    linears = collect_quant_linears(model)
    if not linears:
        raise RuntimeError(f"{path} 中没有识别到可量化 Linear，模块路径协议可能已变")

    if fake_weight:
        apply_weight_fake_quant(model)
    if fake_activation:
        register_activation_fake_quant(model)

    # 只有 fp16 那一路的权重仍是真实 FP，画像与逐层探针都只在它里面采
    collect_profile = case == PROFILE_CASE
    state = {"stats": False, "probe": False}
    stats_by_key: dict[tuple[int, str], ActivationStats] = {}
    errors: dict[tuple[str, int, str], ProjectionError] = {}
    handles: list[Any] = []
    if collect_profile:
        handles = _register_profile_hooks(linears, stats_by_key, errors, state)

    state["stats"] = True
    total_nll, total_tokens = 0.0, 0
    for ids in chunks:
        chunk_nll, chunk_tokens = _chunk_nll(llm, ids)
        total_nll += chunk_nll
        total_tokens += chunk_tokens
    state["stats"] = False
    corpus_ppl = math.exp(total_nll / total_tokens)

    if collect_profile:
        state["probe"] = True
        for ids in chunks[: config.probe_samples]:
            llm.forward_logits(ids)
        state["probe"] = False

    sample_ids = tokenizer(_SAMPLE_TEXT_PATH.read_text(encoding="utf-8")).input_ids[
        :_MAX_MODEL_LEN
    ]
    sample_nll, sample_tokens = _chunk_nll(llm, sample_ids)
    sample_ppl = math.exp(sample_nll / sample_tokens)

    for handle in handles:
        handle.remove()
    rows = (
        _build_rows(linears, stats_by_key, errors, config.heavy_tail_sigma)
        if collect_profile
        else ()
    )
    return AttributionResult(
        case=case,
        sample_ppl=sample_ppl,
        corpus_ppl=corpus_ppl,
        num_chunks=len(chunks),
        num_tokens=total_tokens,
        dataset_fingerprint=fingerprint_chunks(chunks),
        rows=rows,
    )


def _register_profile_hooks(
    linears: list[tuple[int, str, nn.Module]],
    stats_by_key: dict[tuple[int, str], ActivationStats],
    errors: dict[tuple[str, int, str], ProjectionError],
    state: dict[str, bool],
) -> list[Any]:
    """挂"画像 + 逐层探针"pre-hook。两者共用同一批 hook，靠 `state` 开关分阶段生效。

    探针在同一个 x 上算四种组合的输出：以真实 (x, W) 的输出为参照，分别换成 fake 权重、
    fake 激活、两者都换，得到该层各自注入的误差。这样测出的是"这一层的量化贡献"，与
    整模型的误差累积无关，因此可以跨层直接比较。
    """
    handles = []
    for layer_id, projection, module in linears:
        key = (layer_id, projection)
        stats_by_key[key] = new_activation_stats(
            layer_id, projection, module.weight.shape[-1], module.weight.device
        )
        for case in PROBE_CASES:
            errors[(case, layer_id, projection)] = ProjectionError()

        def hook(mod, args, _key=key):
            x = args[0].reshape(-1, args[0].shape[-1])
            if state["stats"]:
                update_activation_stats(stats_by_key[_key], x)
            if state["probe"]:
                probe_module_errors(
                    x,
                    mod.weight,
                    {case: errors[(case, *_key)] for case in PROBE_CASES},
                )
            return None

        handles.append(module.register_forward_pre_hook(hook))
    return handles


def _build_rows(
    linears: list[tuple[int, str, nn.Module]],
    stats_by_key: dict[tuple[int, str], ActivationStats],
    errors: dict[tuple[str, int, str], ProjectionError],
    heavy_tail_sigma: float,
) -> tuple[dict[str, Any], ...]:
    """逐 (case, layer_id, projection) 展开成结果行，画像列在同层的三行里重复。"""
    rows = []
    for layer_id, projection, module in linears:
        stats = stats_by_key[(layer_id, projection)]
        summary = summarize_activation_stats(stats, heavy_tail_sigma)
        decision = classify_outlier_pattern(stats, heavy_tail_sigma)
        for case in PROBE_CASES:
            row = {
                "case": case,
                "layer_id": layer_id,
                "projection": projection,
                "k": stats.k,
                "token_count": stats.token_count,
            }
            row.update(errors[(case, layer_id, projection)].summary())
            row.update(summary)
            row["outlier_pattern"] = decision.pattern
            row["asymmetric_candidate"] = decision.asymmetric_candidate
            rows.append(row)
    return tuple(rows)


def _run_child() -> int:
    config = AttributionConfig(
        model_path=Path(os.environ[_CHILD_MODEL]),
        num_samples=int(os.environ["ATTRIBUTION_NUM_SAMPLES"]),
        seq_len=int(os.environ["ATTRIBUTION_SEQ_LEN"]),
        heavy_tail_sigma=float(os.environ["ATTRIBUTION_HEAVY_TAIL_SIGMA"]),
        seed=int(os.environ[_CHILD_SEED]),
        probe_samples=int(os.environ[_CHILD_PROBE_SAMPLES]),
    )
    result = run_attribution_case(os.environ[_CHILD_CASE], config)
    print(RESULT_PREFIX + json.dumps(result.to_json(), ensure_ascii=False))
    return 0


# --- 父进程：调度、聚合与报告 --------------------------------------------------


def _spawn_case(
    case: str, model_path: Path, section: Mapping, seed: int, probe_samples: int
) -> AttributionResult:
    env = dict(
        os.environ,
        **{
            _CHILD_FLAG: "1",
            _CHILD_CASE: case,
            _CHILD_MODEL: str(model_path),
            _CHILD_SEED: str(seed),
            _CHILD_PROBE_SAMPLES: str(probe_samples),
            "ATTRIBUTION_NUM_SAMPLES": str(section["num_samples"]),
            "ATTRIBUTION_SEQ_LEN": str(section["seq_len"]),
            "ATTRIBUTION_HEAVY_TAIL_SIGMA": str(section["heavy_tail_sigma"]),
        },
    )
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.activation_quant_analysis"],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
    )
    line = next(
        (l for l in proc.stdout.splitlines() if l.startswith(RESULT_PREFIX)), None
    )
    if line is None:
        raise RuntimeError(
            f"case {case} 未产出结果（退出码 {proc.returncode}）\n"
            f"--- stdout ---\n{proc.stdout[-2000:]}\n--- stderr ---\n{proc.stderr[-2000:]}"
        )
    return AttributionResult.from_json(json.loads(line[len(RESULT_PREFIX) :]))


def find_sample_ppl_anomalies(case_rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """列出 sample PPL 反而低于 FP 基准的 case。

    量化不可能让模型变好，出现负的 Δ 只能说明那份短样本的噪声大于被测效应。把它自动
    标出来，而不是留在正文里写一句"样本量不足"：读报告的人下一次一定会想拿这张表里的
    某个数字去比较，得让越界这件事在数据旁边就写着。
    """
    return [
        str(row["case"])
        for row in case_rows
        if row["case"] != PROFILE_CASE and row["delta_sample_ppl"] < 0
    ]


def _median(values: Iterable[float]) -> float:
    data = [v for v in values if math.isfinite(v)]
    return statistics.median(data) if data else 0.0


def run(
    config: Mapping[str, Any],
    output: Path,
    seed: int,
    model_key: str,
    probe_samples: int,
) -> int:
    """逐 case 起子进程、汇总、写 JSONL/manifest/Markdown，返回决策门退出码。"""
    section = config["attribution"]
    model_path = resolve_model_path(config, model_key)
    results: dict[str, AttributionResult] = {}
    for case in section["cases"]:
        print(f"[跑] {case} ({model_path}) ...")
        result = _spawn_case(case, model_path, section, seed, probe_samples)
        results[case] = result
        print(
            f"  corpus_ppl={result.corpus_ppl:.4f} sample_ppl={result.sample_ppl:.4f} "
            f"tokens={result.num_tokens} rows={len(result.rows)}"
        )

    fingerprints = {r.dataset_fingerprint for r in results.values()}
    if len(fingerprints) != 1:
        raise RuntimeError(f"各 case 的数据指纹不一致，结果不可比：{fingerprints}")

    baseline = results[PROFILE_CASE]
    case_rows = [
        {
            "case": case,
            "sample_ppl": result.sample_ppl,
            "corpus_ppl": result.corpus_ppl,
            "delta_sample_ppl": result.sample_ppl - baseline.sample_ppl,
            "delta_corpus_ppl": result.corpus_ppl - baseline.corpus_ppl,
            "num_chunks": result.num_chunks,
            "num_tokens": result.num_tokens,
        }
        for case, result in results.items()
    ]
    layer_rows = list(baseline.rows)

    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(_DATA_DIR / _CASES_FILENAME, case_rows)
    write_jsonl_atomic(_DATA_DIR / _LAYERS_FILENAME, layer_rows)
    manifest = build_run_manifest(
        config,
        dataset_fingerprint=baseline.dataset_fingerprint,
        warmup=0,
        repeats=1,
    )
    write_json_atomic(_DATA_DIR / _MANIFEST_FILENAME, manifest.to_json())

    return _report(case_rows, layer_rows, manifest, output, model_path, section)


def report_only(config: Mapping[str, Any], output: Path, model_key: str) -> int:
    """只从已落盘的 JSONL 重新生成 Markdown，不跑任何 GPU 工作。

    JSONL 是结果事实源，Markdown 只是它的一个视图——改了报告排版或新增一段判定，就该
    能直接从事实源重放出来，而不是为了改一行措辞把 Qwen3-4B 的四路重跑一遍。
    """
    case_rows = _read_jsonl(_DATA_DIR / _CASES_FILENAME)
    layer_rows = _read_jsonl(_DATA_DIR / _LAYERS_FILENAME)
    manifest = RunManifest.from_json(
        load_json_object(_DATA_DIR / _MANIFEST_FILENAME, QuantConfigError)
    )
    return _report(
        case_rows,
        layer_rows,
        manifest,
        output,
        resolve_model_path(config, model_key),
        config["attribution"],
    )


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise QuantConfigError(
            f"缺少结果事实源 {path}；先跑一次完整归因再用 --report-only"
        )
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _report(
    case_rows: list[dict],
    layer_rows: list[dict],
    manifest,
    output: Path,
    model_path: Path,
    section: Mapping,
) -> int:
    """从结构化结果生成报告并给出决策门退出码。"""
    baseline_corpus = next(
        row["corpus_ppl"] for row in case_rows if row["case"] == PROFILE_CASE
    )
    by_case = {row["case"]: row["corpus_ppl"] for row in case_rows}
    delta_w = by_case["w8a16_fake"] - baseline_corpus
    delta_a = by_case["w16a8_fake"] - baseline_corpus
    a_dominant = delta_a > delta_w

    _write_doc(
        output,
        case_rows,
        layer_rows,
        manifest,
        delta_w,
        delta_a,
        a_dominant,
        model_path,
        section,
    )
    print(f"\n已写结果：{output}")
    if not manifest.is_official:
        print(
            f"[警告] 本次运行不是正式结果，缺: {', '.join(manifest.missing_for_official())}"
        )
    anomalies = find_sample_ppl_anomalies(case_rows)
    if anomalies:
        print(
            f"[警告] {'、'.join(anomalies)} 的 sample PPL 低于 FP 基准："
            "短样本噪声大于被测效应，结论只依据 corpus 口径"
        )
    if a_dominant:
        print(
            f"[决策门通过] A 误差主导（ΔPPL A={delta_a:.4f} > W={delta_w:.4f}），Task 3 解锁"
        )
        return 0
    print(
        f"[决策门停止] W 误差不低于 A（ΔPPL W={delta_w:.4f} >= A={delta_a:.4f}）："
        "暂停 SmoothQuant，先审计 W scale、loader 与 PPL harness"
    )
    return 1


def _write_doc(
    path: Path,
    case_rows: list[dict],
    layer_rows: list[dict],
    manifest,
    delta_w: float,
    delta_a: float,
    a_dominant: bool,
    model_path: Path,
    section: Mapping,
) -> None:
    total = delta_w + delta_a
    lines = [
        "# Task 1 — W/A 误差归因与激活画像",
        "",
        f"- git revision: `{manifest.git_revision[:7]}`；GPU: {manifest.gpu_name}；"
        f"driver {manifest.driver_version}；torch {manifest.torch_version}；"
        f"triton {manifest.triton_version}",
        f"- 模型：`{model_path}`（源 dtype BF16；case 名 `fp16` 沿用手册口径，实测是 BF16 oracle）",
        f"- 语料：wikitext-2 **test**，{section['num_samples']}×{section['seq_len']} token；"
        f"数据指纹 `{manifest.dataset_fingerprint[:16]}…`",
        f"- 正式结果: {'是' if manifest.is_official else '否（缺 ' + ', '.join(manifest.missing_for_official()) + '）'}",
        "- 原始数据：`docs/superpowers/results/data/stage3/activation-attribution-cases.jsonl`、",
        "  `docs/superpowers/results/data/stage3/activation-attribution-layers.jsonl`",
        "- 四路全部使用 FP GEMM 的 fake-quant，排除真实 INT8 kernel 的数值差异。",
        "",
        "## 1. 四配置 PPL",
        "",
        "`corpus_ppl` 是 wikitext-2 test 全量口径，作为决策依据；`sample_ppl` 是 Stage 1 的",
        "短样本口径（`benchmarks/wikitext_sample.txt`），只为与既有基线数字对齐，样本量不足",
        "以支撑结论。",
        "",
        "| case | corpus PPL | Δcorpus | sample PPL | Δsample |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in case_rows:
        lines.append(
            f"| {row['case']} | {row['corpus_ppl']:.4f} | {row['delta_corpus_ppl']:+.4f} | "
            f"{row['sample_ppl']:.4f} | {row['delta_sample_ppl']:+.4f} |"
        )

    anomalies = find_sample_ppl_anomalies(case_rows)
    if anomalies:
        lines += [
            "",
            f"> **短样本口径不可用于结论**：{'、'.join(anomalies)} 的 sample PPL 反而**低于** FP 基准。",
            "> 量化不会让模型变好，这说明 `wikitext_sample.txt`（约 250 token）的噪声已经大于",
            "> 被测效应。本报告的一切结论只依据 corpus 口径；sample 列仅用于与 Stage 1 的历史",
            "> 数字对位，不参与任何判定。Stage 1 记录的 naive W8A8 `+1.11` 同样出自该短样本，",
            "> 精度门（手册 §8.5）应在 Task 3 换用 corpus 口径重新标定。",
        ]

    lines += [
        "",
        "## 2. 决策门",
        "",
        "判定只用 corpus 口径（16352 token），不用短样本。",
        "",
        f"- W 单独掉点 ΔPPL(w8a16) = **{delta_w:+.4f}**",
        f"- A 单独掉点 ΔPPL(w16a8) = **{delta_a:+.4f}**",
        f"- A 占两者之和的比例 = **{_safe_ratio(delta_a, total) * 100:.1f}%**",
        "",
        f"**结论：{'A 误差主导，Task 3（SmoothQuant）解锁' if a_dominant else 'W 误差不低于 A，暂停 SmoothQuant，先审计 W scale、loader 与 PPL harness'}**",
        "",
        "## 3. 逐 projection 聚合",
        "",
        "误差列取该 projection 全部层的中位数；画像列同理。`relative_l2` 是**逐层局部**误差",
        "（同一份真实输入下，只把该层换成 fake 量化后的输出偏差），不是误差累积，因此可跨层比较。",
        "",
        "| projection | case | relative_l2 中位 | cosine 中位 | max_abs 中位 | 通道集中度 | token 集中度 | 重尾通道占比 | 偏斜度 | 主 pattern |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for projection in PROJECTIONS:
        for case in PROBE_CASES:
            group = [
                r
                for r in layer_rows
                if r["projection"] == projection and r["case"] == case
            ]
            if not group:
                continue
            patterns = [r["outlier_pattern"] for r in group]
            lines.append(
                f"| {projection} | {case} | "
                f"{_median(r['relative_l2'] for r in group):.5f} | "
                f"{_median(r['cosine'] for r in group):.6f} | "
                f"{_median(r['max_abs'] for r in group):.4f} | "
                f"{_median(r['channel_concentration'] for r in group):.2f} | "
                f"{_median(r['token_concentration'] for r in group):.2f} | "
                f"{_median(r['heavy_tail_ratio'] for r in group):.4f} | "
                f"{_median(r['asymmetry'] for r in group):+.3f} | "
                f"{max(set(patterns), key=patterns.count)} |"
            )

    a_rows = [r for r in layer_rows if r["case"] == "w16a8_fake"]
    worst = sorted(a_rows, key=lambda r: r["relative_l2"], reverse=True)[:10]
    lines += [
        "",
        "## 4. A8 误差最大的 10 个模块",
        "",
        "| layer | projection | relative_l2 | cosine | 通道集中度 | 最热 1% 通道命中率 | 偏斜度 | pattern |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in worst:
        lines.append(
            f"| {row['layer_id']} | {row['projection']} | {row['relative_l2']:.5f} | "
            f"{row['cosine']:.6f} | {row['channel_concentration']:.2f} | "
            f"{row['top_channel_hit_ratio']:.3f} | {row['asymmetry']:+.3f} | "
            f"{row['outlier_pattern']} |"
        )

    patterns = [r["outlier_pattern"] for r in a_rows]
    asymmetric = [r for r in a_rows if r["asymmetric_candidate"]]
    lines += [
        "",
        "## 5. 画像分类汇总",
        "",
        "| pattern | 模块数 |",
        "|---|---:|",
    ]
    for pattern in ("fixed_channel", "transient_token", "mild"):
        lines.append(f"| {pattern} | {patterns.count(pattern)} |")
    lines += [
        "",
        f"非对称 A8 候选模块数：**{len(asymmetric)}** / {len(a_rows)}"
        + (
            "（按 projection："
            + "、".join(
                f"{p}={sum(1 for r in asymmetric if r['projection'] == p)}"
                for p in PROJECTIONS
            )
            + "）"
            if asymmetric
            else ""
        ),
        "",
        "判定口径写在 `benchmarks/activation_quant_analysis.py:classify_outlier_pattern`：",
        "固定通道离群要求通道集中度 ≥ sigma **且**最热 1% 通道吃下过半 token 的 absmax；",
        "只有排除固定通道后，高 token 集中度才判为瞬时尖峰。",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if os.environ.get(_CHILD_FLAG) == "1":
        return _run_child()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE3_CONFIG_PATH)
    parser.add_argument(
        "--output", type=Path, default=_RESULT_DIR / "stage3-activation-attribution.md"
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--model-key", default="fp", help="benchmark 配置 models 里的键（fp / smoke）"
    )
    parser.add_argument("--probe-samples", type=int, default=_DEFAULT_PROBE_SAMPLES)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="不跑模型，只从已落盘的 JSONL 重新生成 Markdown",
    )
    args = parser.parse_args()
    config = load_benchmark_config(args.config)
    if args.report_only:
        return report_only(config, args.output, args.model_key)
    return run(
        config,
        args.output,
        args.seed if args.seed is not None else config["seed"],
        args.model_key,
        args.probe_samples,
    )


if __name__ == "__main__":
    raise SystemExit(main())
