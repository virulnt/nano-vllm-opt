"""论文实验的三套 workload：按作者冻结脚本复刻采样链，产出可指纹化的请求列表。

血缘与版本
----------
采样函数逐条复刻自 Yang Shen 等人 *Recency/Frequency Adaptive KV Caching for LLM
Serving*（arXiv 2606.21238v1）的实验仓库
``Y-aang/vllm-arc-test-scripts``，revision ``a9a2277f98d86ae21ec71501e335aa09779a01f0``：

- ``synthesis/Quality/quality_distshift_sample.py``
- ``synthesis/WikiQA/wikiqa_distshift_sample.py``、``synthesis/WikiQA/download_wikiqa.py``
- ``burst/qwen-bailian-usagetraces-anon/process_json.py`` 与 ``process_batch_inference.py``

**该仓库没有 LICENSE 文件**，因此这里不重新分发它的脚本，只按读到的方法重新实现，
并逐条标注对应的原文件与行为。作者引擎仓库（Apache-2.0）的代码另见
``tests/helpers/prefix_arc_reference.py``。

三条必须照做、极易被"顺手优化"掉的细节
--------------------------------------

1. **WikiQA 采样前有一次空转的 ``power_law_with_hotspot``**。它的结果被随后的
   ``distribution_shift_sampling`` 覆盖，但**消耗了 NumPy RNG**。删掉这个"无用调用"
   再宣称同 seed 等价是错的。QuALITY 的同名调用被注释掉了，两套不能互相套用。
2. **``np.random.shuffle(data)`` 原地打乱**，且每个窗口打乱一次。传进去的列表在采样
   过程中被改写，窗口之间的分布因此真的在漂移——这正是 distribution shift 的来源。
3. **Trace A 的伪文本末尾有一次字符切片** ``[:-16]``，切的是**字符**不是 token。
   "16 个单字符词"也不等于 16 个 tokenizer token，落到真实 tokenizer 上要按实际结果核对。

规模缩减
--------
按 §11.5：只按**整窗口**缩减，不抽稀请求、不截断 prompt、不改 Zipf 参数与窗口大小。
``distribution_shift_sampling`` 的窗口循环是顺序消耗 RNG 的，因此"少跑几个窗口"与
"跑满再截断前几个窗口"给出同一批样本；本模块取前者，并把 ``scaled_from`` 写进结果。
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

__all__ = [
    "PaperRequestList",
    "SCRIPTS_REVISION",
    "QUALITY_SPLIT_URLS",
    "TRACE_A_DEFAULT_PATH",
    "append_random_question",
    "block_to_tokens",
    "build_quality_requests",
    "build_trace_a_requests",
    "build_wikiqa_requests",
    "distribution_shift_sampling",
    "fingerprint_prompts",
    "load_quality_corpus",
    "load_trace_a_records",
    "load_wikiqa_corpus",
    "load_wikiqa_pairs",
    "load_wikipedia_articles",
    "power_law_with_hotspot",
    "trace_a_pseudo_text",
    "warmup_split",
]

#: 采样方法所依据的作者实验仓库 revision，写进 manifest 用。
SCRIPTS_REVISION = "a9a2277f98d86ae21ec71501e335aa09779a01f0"

#: QuALITY v1.0.1 HTML-stripped 三个 split，与作者脚本里的 URL 逐字相同。
QUALITY_SPLIT_URLS = {
    "train": "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.train",
    "dev": "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.dev",
    "test": "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.test",
}

#: Trace A 的本地快照（Apache-2.0，alibaba-edu/qwen-bailian-usagetraces-anon）。
TRACE_A_DEFAULT_PATH = Path.home() / "refs" / "qwen-bailian-usagetraces-anon" / "traceA.jsonl"

#: 论文主实验的采样规模：6 个窗口 × 512 请求 = 3,072。
PAPER_QA_WINDOWS = 6
PAPER_QA_WINDOW_SIZE = 512
#: 作者两个 QA 脚本都用 seed 42（`random.seed(42)` + `np.random.seed(42)`）。
PAPER_SEED = 42


@dataclass(frozen=True)
class PaperRequestList:
    """一套 workload 的请求列表及其完整运行身份。

    Attributes:
        workload: ``quality`` | ``wikiqa`` | ``trace_a``。
        prompts: 按原始顺序排列的 prompt 文本。QA 是 ``doc + " " + question``，
            Trace A 是匿名 block hash 映射出的伪文本。**不加 chat template、不 padding、
            不按块边界对齐**——真实 token 边界差异本身属于实验。
        lineage: ``source`` 表示与作者同一条数据血缘；``substituted_corpus`` 表示
            方法照做但语料换过，结论里必须成对标注，不与论文数字并列。
        seed: 采样 seed。
        fingerprint: prompt 列表的 sha256，用来证明各档策略跑的是同一批请求。
        scaled_from: 论文规模；等于 ``len(prompts)`` 表示未缩减。
        window_size / windows: 采样窗口口径，Trace A 无窗口概念时为 None。
        notes: 其余需要进 manifest 的字段（语料来源、切片规则等）。
    """

    workload: str
    prompts: list[str]
    lineage: str
    seed: int
    fingerprint: str
    scaled_from: int
    window_size: int | None = None
    windows: int | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def is_scaled(self) -> bool:
        return len(self.prompts) != self.scaled_from

    def manifest_fields(self) -> dict[str, Any]:
        """给 ``protocol.build_run_manifest`` 的补充字段。"""
        return {
            "workload": self.workload,
            "lineage": self.lineage,
            "scripts_revision": SCRIPTS_REVISION,
            "seed": self.seed,
            "num_requests": len(self.prompts),
            "scaled_from": self.scaled_from,
            "scaled": self.is_scaled,
            "window_size": self.window_size,
            "windows": self.windows,
            "request_fingerprint": self.fingerprint,
            **self.notes,
        }


def fingerprint_prompts(prompts: "list[str]") -> str:
    """请求列表指纹。逐条带长度前缀再哈希，避免拼接歧义。"""
    digest = hashlib.sha256()
    for prompt in prompts:
        raw = prompt.encode("utf-8")
        digest.update(str(len(raw)).encode("ascii"))
        digest.update(b"\0")
        digest.update(raw)
    return digest.hexdigest()


# --- 作者的两个采样器 -----------------------------------------------------------


def power_law_with_hotspot(
    data,
    total_length: int = 150,
    exponent: float = 1.0,
    window_size: int = 30,
    hotspot_ratio: float = 0.10,
    hotspot_boost: int = 10,
) -> list:
    """幂律 + 每窗口随机热点加权采样。

    默认值取自 WikiQA 脚本（``total_length=150``、``window_size=30``）。**在 WikiQA 链路
    里它的返回值会被丢弃**，保留调用只为消耗与原脚本相同的 NumPy RNG（见模块 docstring）。
    """
    num_windows = total_length // window_size
    result: list = []
    num_elements = len(data)
    values = np.arange(1, num_elements + 1)
    base_prob = values ** -exponent
    base_prob /= base_prob.sum()

    for _ in range(num_windows):
        hotspot_indices = np.random.choice(
            num_elements, size=max(1, int(hotspot_ratio * window_size)), replace=False
        )
        prob = base_prob.copy()
        prob[hotspot_indices] *= hotspot_boost
        prob /= prob.sum()
        sampled_indices = np.random.choice(num_elements, size=window_size, p=prob)
        result.extend([data[i] for i in sampled_indices])
    return result


def distribution_shift_sampling(
    data,
    total_length: int = PAPER_QA_WINDOWS * PAPER_QA_WINDOW_SIZE,
    window_size: int = PAPER_QA_WINDOW_SIZE,
    exponent: float = 1.0,
    shuffle_each_window: bool = True,
) -> list:
    """论文两套 QA workload 的采样器：每窗口先原地打乱、再按幂律抽样。

    打乱是**原地**的，因此文档的热度排名逐窗口重排——分布漂移就来自这里，把
    ``shuffle_each_window`` 关掉等于换了个 workload。窗口循环顺序消耗 RNG，所以
    少跑几个窗口得到的就是跑满时的前几个窗口。
    """
    num_windows = total_length // window_size
    result: list = []

    for _ in range(num_windows):
        if shuffle_each_window:
            np.random.shuffle(data)

        num_elements = len(data)
        values = np.arange(1, num_elements + 1)
        base_prob = values ** -exponent
        base_prob /= base_prob.sum()

        sampled_indices = np.random.choice(len(data), size=window_size, p=base_prob)
        result.extend([data[i] for i in sampled_indices])
    return result


def append_random_question(sampled_texts, grouped_data) -> list[str]:
    """每条采样到的文档后面接一个随机 question，模板是 ``doc + " " + question``。

    用的是 Python 的 ``random``（不是 NumPy），在两个 NumPy 采样器之后消耗，
    顺序不能换。

    Raises:
        KeyError: 采样到的文档不在 ``grouped_data`` 里，或它没有任何 question。
            作者在这里是 ``assert False``；这里换成显式异常，行为等价（都不静默跳过）。
    """
    appended = []
    for text in sampled_texts:
        questions = grouped_data.get(text)
        if not questions:
            raise KeyError("采样到的文档没有对应 question，采样输入与语料不匹配")
        appended.append(text + " " + random.choice(questions))
    return appended


def _seed_everything(seed: int) -> None:
    """作者两个脚本都在文件顶部这么做，顺序也是先 random 后 numpy。"""
    random.seed(seed)
    np.random.seed(seed)


# --- QuALITY -------------------------------------------------------------------


def load_quality_corpus(cache_dir: Path | str | None = None) -> dict[str, list[str]]:
    """下载 QuALITY v1.0.1 HTML-stripped 三个 split，按 article 分组。

    分组顺序即三个 split 的读取顺序（train → dev → test），文档在 ``dict`` 里的顺序
    就是采样的初始顺序，**不能改成排序或去重后重排**：``distribution_shift_sampling``
    的幂律权重按下标给，换了顺序就换了热度分布。

    Args:
        cache_dir: 给定时把原始 split 缓存到该目录，避免每次重跑都下载。

    Returns:
        ``{article: [question, ...]}``。

    Raises:
        OSError: 任一 split 取不到。不做部分成功——少一个 split 就换了语料。
    """
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[str]] = defaultdict(list)
    for split, url in QUALITY_SPLIT_URLS.items():
        text = None
        local = cache / f"QuALITY.v1.0.1.htmlstripped.{split}" if cache else None
        if local and local.exists():
            text = local.read_text(encoding="utf-8")
        if text is None:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - 固定的 raw.githubusercontent URL
                text = response.read().decode("utf-8")
            if local:
                local.write_text(text, encoding="utf-8")
        for line in text.strip().splitlines():
            # 作者在这里 catch JSONDecodeError 并只记账继续；保持同样的宽容度，
            # 否则语料条数会与原脚本对不上
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            article = sample["article"].strip()
            grouped[article].extend(q["question"] for q in sample["questions"])
    if not grouped:
        raise OSError("QuALITY 语料为空，检查网络或 URL")
    return dict(grouped)


def build_quality_requests(
    grouped_data: dict[str, list[str]],
    *,
    windows: int = PAPER_QA_WINDOWS,
    window_size: int = PAPER_QA_WINDOW_SIZE,
    seed: int = PAPER_SEED,
) -> PaperRequestList:
    """QuALITY 的请求列表（论文 Figure 3）。

    与作者脚本的唯一差别是窗口数可缩：``windows < 6`` 时得到的是跑满时的前 N 个窗口，
    并在结果里标 ``scaled``。**没有** ``power_law_with_hotspot`` 的空转调用——
    QuALITY 脚本里那一行是注释掉的（与 WikiQA 不同）。
    """
    if windows <= 0:
        raise ValueError(f"windows 必须为正，实际 {windows}")
    _seed_everything(seed)
    # list(grouped_data) 保留插入顺序 = split 读取顺序；采样器会原地打乱这个副本
    selected_texts = list(grouped_data)
    sampled = distribution_shift_sampling(
        selected_texts, total_length=windows * window_size, window_size=window_size
    )
    prompts = append_random_question(sampled, grouped_data)
    return PaperRequestList(
        workload="quality",
        prompts=prompts,
        lineage="source",
        seed=seed,
        fingerprint=fingerprint_prompts(prompts),
        scaled_from=PAPER_QA_WINDOWS * window_size,
        window_size=window_size,
        windows=windows,
        notes={
            "corpus": "QuALITY v1.0.1 htmlstripped (train+dev+test)",
            "template": 'doc + " " + question',
            "num_documents": len(selected_texts),
            "dead_rng_call": False,
        },
    )


# --- WikiQA --------------------------------------------------------------------


def build_wikiqa_requests(
    grouped_data: dict[str, list[str]],
    *,
    windows: int = PAPER_QA_WINDOWS,
    window_size: int = PAPER_QA_WINDOW_SIZE,
    seed: int = PAPER_SEED,
    lineage: str = "substituted_corpus",
) -> PaperRequestList:
    """WikiQA 的请求列表（论文 Figure 4）。

    **与 QuALITY 的唯一方法差异**：先调用一次 ``power_law_with_hotspot``，结果丢弃但
    RNG 已被消耗。少了这一步，同一个 seed 会给出完全不同的样本序列。

    ``lineage`` 默认 ``substituted_corpus``：作者用的
    ``Cohere/wikipedia-22-12-en-embeddings`` 已下架（2026-09-05 实测数据集页与 API 均
    返回 401），本地按 ``document_title`` 用可得的维基语料重建 ``title → 全文``。
    方法照做、语料血缘不同，结论里必须成对标注，不与论文 Figure 4 的数字并列。
    只有确实拿到作者原语料时才允许传 ``lineage="source"``。
    """
    if windows <= 0:
        raise ValueError(f"windows 必须为正，实际 {windows}")
    if lineage not in ("source", "substituted_corpus"):
        raise ValueError(f"未知的 lineage: {lineage!r}")
    _seed_everything(seed)
    selected_texts = list(grouped_data)
    # 空转调用：结果被下一行覆盖，但 NumPy RNG 已被消耗（见模块 docstring 第 1 条）
    power_law_with_hotspot(selected_texts)
    sampled = distribution_shift_sampling(
        selected_texts, total_length=windows * window_size, window_size=window_size
    )
    prompts = append_random_question(sampled, grouped_data)
    return PaperRequestList(
        workload="wikiqa",
        prompts=prompts,
        lineage=lineage,
        seed=seed,
        fingerprint=fingerprint_prompts(prompts),
        scaled_from=PAPER_QA_WINDOWS * window_size,
        window_size=window_size,
        windows=windows,
        notes={
            "corpus": "microsoft/wiki_qa questions + 替代维基语料"
            if lineage == "substituted_corpus"
            else "作者原始 doc_query_dict",
            "template": 'doc + " " + question',
            "num_documents": len(selected_texts),
            "dead_rng_call": True,
            "original_corpus_unavailable": lineage == "substituted_corpus",
        },
    )


# --- Trace A -------------------------------------------------------------------


def block_to_tokens(block_id: int, block_size: int = 16, vocab: "list[str] | None" = None) -> str:
    """把一个匿名 block hash 映射成 ``block_size`` 个单字符"词"。

    每个 block 用自己的 ``Random(block_id)``，因此同一个 hash 恒得同一段文本——
    这正是让前缀缓存能命中的机制。词表是 ``b``..``z``（作者刻意不含 ``a``）。
    """
    if vocab is None:
        vocab = [chr(i) for i in range(ord("b"), ord("z") + 1)]
    rng = random.Random(block_id)
    return " ".join(rng.choice(vocab) for _ in range(block_size))


def trace_a_pseudo_text(hash_ids: "list[int]", block_size: int = 16) -> str:
    """一条 Trace A 请求的伪文本：逐块展开后**按字符**切掉末尾 16 个。

    切的是字符不是 token，也不是一个完整 block（一个 block 展开后是 31 个字符）。
    这个切片会破坏最后一个 block 的内容，因此最后一块在不同请求间不再共享——照做，
    不"修正"。
    """
    return " ".join(block_to_tokens(x, block_size) for x in hash_ids)[:-block_size]


def load_trace_a_records(path: Path | str | None = None) -> list[dict[str, Any]]:
    """读 ``qwen_traceA_blksz_16.jsonl``，保留原始请求顺序。

    Raises:
        FileNotFoundError: 快照不在。Trace A 是 Apache-2.0 的公开数据，缺了就停这一格，
            不用别的 trace 顶替。
    """
    source = Path(path) if path else TRACE_A_DEFAULT_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Trace A 快照不存在：{source}。"
            "从 https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon 取 "
            "qwen_traceA_blksz_16.jsonl（Git LFS）。"
        )
    with source.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_trace_a_requests(
    records: "list[dict[str, Any]]",
    *,
    limit: int | None = None,
    block_size: int = 16,
) -> PaperRequestList:
    """Trace A 的请求列表（论文 Figure 5）。

    保留**原始请求顺序**（trace 自带时间序），不重排、不抽稀。``limit`` 只截前缀，
    对应 §11.5 的"按整窗口缩减"在这条 trace 上的形态：它没有窗口，能整段保留的只有
    前缀，因此缩减后必须标 ``scaled``，并且 warmup 段仍取前 20,000 条的同一比例。
    """
    total = len(records)
    used = records if limit is None else records[:limit]
    prompts = [trace_a_pseudo_text(r["hash_ids"], block_size) for r in used]
    return PaperRequestList(
        workload="trace_a",
        prompts=prompts,
        lineage="source",
        seed=PAPER_SEED,
        fingerprint=fingerprint_prompts(prompts),
        scaled_from=total,
        notes={
            "corpus": "alibaba-edu/qwen-bailian-usagetraces-anon qwen_traceA_blksz_16.jsonl",
            "template": "hash_ids → 伪文本，末尾按字符切 16",
            "block_size": block_size,
            "order": "原始 trace 顺序",
            "dead_rng_call": False,
        },
    )


# --- warmup 与规模记账 ----------------------------------------------------------

#: 作者主脚本的默认冷启动边界（`test_script_batch.py --cold_start`）。
PAPER_COLD_START = 20_000


def warmup_split(num_requests: int, warmup_requests: int) -> tuple[int, int]:
    """按**请求下标**切 warmup 与统计段，返回 ``(warmup, counted)``。

    统一到请求下标是刻意的：作者脚本的机制日志用循环下标（按 batch 步进）、延迟切片
    用请求计数，``batch_size > 1`` 时两者不一致（缺陷 A3）。这里只保留一种口径。

    被裁掉的请求**照常执行并写入 cache**——warmup 的作用是把 cache 捂热，不是丢弃它
    的效果。QA 两套按论文是全量统计（``warmup_requests=0``），Trace A 是前 20,000 条
    只捂热。

    Raises:
        ValueError: warmup 段吃掉了全部请求，统计段为空。
    """
    if warmup_requests < 0:
        raise ValueError(f"warmup_requests 必须非负，实际 {warmup_requests}")
    counted = num_requests - warmup_requests
    if counted <= 0:
        raise ValueError(
            f"warmup 段 {warmup_requests} 条吃掉了全部 {num_requests} 条请求，统计段为空。"
            "缩减规模时 warmup 比例必须一起缩，不能只缩总量。"
        )
    return warmup_requests, counted


def scaled_warmup(total_original: int, warmup_original: int, total_local: int) -> int:
    """按同一比例把论文的 warmup 段缩到本机规模，向下取整。

    Trace A 缩到 N 条时，warmup 必须跟着缩，否则统计段的 cache 热度与论文不可比。
    """
    if total_original <= 0:
        raise ValueError("total_original 必须为正")
    return min(total_local - 1, int(warmup_original * total_local / total_original))


# --- WikiQA 的替代语料 ----------------------------------------------------------

#: 维基媒体要求带描述性 User-Agent，否则 403；见 :func:`_get_json`。
_USER_AGENT = "nano-vllm-opt-prefix-cache-benchmark/0.1 (research use; paper reproduction)"

#: 逐行读取 ``microsoft/wiki_qa`` 的 HTTP 接口。作者用 dask 直读 parquet，本环境没有
#: pyarrow / datasets，改用同一份数据集的 rows 接口，内容相同、解析方式不同。
WIKIQA_ROWS_API = "https://datasets-server.huggingface.co/rows"
#: 维基全文。作者的 ``Cohere/wikipedia-22-12-en-embeddings`` 已下架（401），
#: 这里按 ``document_title`` 直接取当前维基的纯文本 extract。
WIKI_EXTRACT_API = "https://en.wikipedia.org/w/api.php"
#: 作者的 split 拼接顺序（``download_wikiqa.py`` 里的 ``["train", "validation", "test"]``）。
WIKIQA_SPLITS = ("train", "validation", "test")


def _get_json(url: str, timeout: float = 120.0, *, attempts: int = 6) -> dict:
    """取一份 JSON，遇限流按指数退避重试。

    两个公开接口都会对连续请求返回 429，而语料要分几百页取——不退避就会在半路
    炸掉，留下一份只有前几页的"语料"，那比取不到更危险（它看起来是成功的）。
    非限流错误直接抛出，不重试也不吞。
    """
    # Wikimedia 对通用 User-Agent 直接返回 403（实测 `Python-urllib` 被拒、带描述性
    # UA 为 200），这是它的接入策略而不是本地配置问题，因此 UA 必须显式给。
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    delay = 2.0
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - 固定的 HTTPS 接口
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 502, 503, 504) or attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise OSError(f"取 {url} 失败")  # pragma: no cover - 循环必然 return 或 raise


def load_wikiqa_pairs(cache_dir: Path | str | None = None, *, page: int = 100) -> list[tuple[str, str]]:
    """``(document_title, question)`` 对，按 train → validation → test 的原始行序。

    顺序照做：作者是 ``dd.concat`` 后按行迭代，分组时的插入顺序决定了后续采样的
    幂律下标。**不去重、不排序。**
    """
    cache = Path(cache_dir) / "wikiqa_pairs.json" if cache_dir else None
    if cache and cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text(encoding="utf-8"))]
    pairs: list[tuple[str, str]] = []
    for split in WIKIQA_SPLITS:
        offset = 0
        while True:
            url = (
                f"{WIKIQA_ROWS_API}?dataset=microsoft%2Fwiki_qa&config=default"
                f"&split={split}&offset={offset}&length={page}"
            )
            payload = _get_json(url)
            rows = payload.get("rows", [])
            if not rows:
                break
            pairs.extend((r["row"]["document_title"], r["row"]["question"]) for r in rows)
            offset += len(rows)
            if len(rows) < page:
                break
    if not pairs:
        raise OSError("wiki_qa 取不到任何行，检查网络或接口")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    return pairs


def load_wikipedia_articles(
    titles: "list[str]", cache_dir: Path | str | None = None, *, batch: int = 1
) -> dict[str, str]:
    """``title → 全文纯文本``。取不到的标题直接缺席，不用摘要或空串顶替。

    这是**替代语料**：作者用的是 2022-12 的维基快照（已下架），这里取当前维基。
    文本内容因此不同，采样方法与 question 集合相同。

    ``batch`` 只能是 1：维基 API 对**整篇**（``explaintext`` 不带 ``exintro``）的
    extract 限制 ``exlimit=1``，一次请求 20 个标题只会返回第一篇的正文，其余全是空
    ``extract``，并在 ``warnings.extracts`` 里说明。这个失败是**静默的**——批量请求
    照常返回 200 与 20 个 page 对象，只是 19 个没有正文，于是语料悄悄缩水到 1/20
    （实测 2,811 个标题只拿到 141 篇）。因此这里检出该 warning 就直接报错，
    不允许把批量当成优化重新引入。
    """
    cache_file = Path(cache_dir) / "wikipedia_articles.json" if cache_dir else None
    articles: dict[str, str] = {}
    if cache_file and cache_file.exists():
        articles = json.loads(cache_file.read_text(encoding="utf-8"))
    missing = [t for t in dict.fromkeys(titles) if t and t not in articles]
    for start in range(0, len(missing), batch):
        chunk = missing[start : start + batch]
        query = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "format": "json",
                "redirects": "1",
                "formatversion": "2",
                "titles": "|".join(chunk),
            }
        )
        payload = _get_json(f"{WIKI_EXTRACT_API}?{query}")
        warning = payload.get("warnings", {}).get("extracts", {}).get("warnings", "")
        if "exlimit" in warning:
            raise OSError(
                f"维基 API 把整篇 extract 的 exlimit 降到 1（{warning.strip()}）："
                f"本次请求了 {len(chunk)} 个标题，只会拿回 1 篇正文。batch 必须为 1。"
            )
        for page in payload.get("query", {}).get("pages", []):
            text = page.get("extract")
            if text:
                articles[page["title"]] = text
        # 重定向：请求用的标题与返回的标题可能不同，两边都记上，否则 wiki_qa 的
        # document_title 查不到自己那篇文章
        for redirect in payload.get("query", {}).get("redirects", []):
            target = articles.get(redirect["to"])
            if target:
                articles[redirect["from"]] = target
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(articles, ensure_ascii=False), encoding="utf-8")
    return articles


def load_wikiqa_corpus(cache_dir: Path | str | None = None) -> dict[str, list[str]]:
    """复刻 ``download_wikiqa.py`` 的分组：以**文章正文**为键收集 question。

    键是正文而不是标题，这一点必须照做——采样器抽的是正文，模板也是
    ``正文 + " " + question``。同一篇文章的多个 question 落进同一个键，于是
    "同文档多次提问"就是前缀复用的来源。

    Raises:
        OSError: wiki_qa 或维基全文取不到。少一半语料就换了 workload，不做部分成功。
    """
    pairs = load_wikiqa_pairs(cache_dir)
    articles = load_wikipedia_articles([title for title, _ in pairs], cache_dir)
    grouped: dict[str, list[str]] = defaultdict(list)
    for title, question in pairs:
        text = articles.get(title)
        if text and title:
            grouped[text].append(question)
    if not grouped:
        raise OSError("WikiQA 替代语料为空：wiki_qa 的标题一篇都没取到正文")
    return dict(grouped)
