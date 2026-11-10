"""Grouped DAPO replay: compare recompute and swap with the same KV block budget."""

import ast
import math
import statistics
from itertools import pairwise
from pathlib import Path
from random import Random

from benchmark.protocol import fingerprint_dataset
from benchmark.replay import Request, parser, run
from quant.manifest import sha256_file


def group_arrivals(num_groups: int, mean_s: float, seed: int) -> list[float]:
    """第 1 组在 0 s 到达，之后组间隔 ~ Exp(均值 `mean_s`)；同 seed 可复现。"""
    if (isinstance(mean_s, bool) or not isinstance(mean_s, (int, float))
            or not math.isfinite(mean_s) or mean_s <= 0):
        raise ValueError(f"rollout_group_interarrival_s 必须是有限正数，实际 {mean_s!r}")
    rng = Random(seed)
    arrivals = [0.0]
    for _ in range(num_groups - 1):
        arrivals.append(arrivals[-1] + rng.expovariate(1.0 / mean_s))
    return arrivals


ARMS = ("recompute", "recompute_watermark", "hybrid_swap", "hybrid_swap_watermark")
STALL_THRESHOLD_S = 1.0
# 主指标每段先扣阈值，同样长的等待被切成多段时会少报；原始断流秒数与段数随之一起报告，
# 并给出几档阈值，供判断策略差异是否只来自切段。
STALL_SENSITIVITY_THRESHOLDS_S = (0.5, 1.0, 2.0)


def _stall_profile(offsets, threshold):
    gaps = [b - a for a, b in pairwise(offsets) if b - a > threshold]
    return {"threshold_s": threshold, "episodes": len(gaps), "wall_s": sum(gaps),
            "excess_s": sum(g - threshold for g in gaps)}


def observe(records, per_group, *, expected=None):
    """停顿只看相邻真实交付间隔，不等于纯抢占开销；TTFT 另报。

    ``total_stall_s`` 为超过 1 s 的部分之和，``stall_wall_s`` 为这些间隔的完整长度，
    ``stall_episodes`` 为段数；``max_gap_s`` 是该请求最长的一次交付间隔（max ITL）。
    """
    if type(per_group) is not int or per_group < 1:
        raise ValueError("rollouts_per_prompt 必须为正整数")
    records = sorted(records, key=lambda r: r["request_id"])
    if expected is not None and len(records) != expected:
        raise ValueError("rollout 请求数与计划不符，不能丢弃未入场请求")
    if (not records or [r["request_id"] for r in records] != list(range(len(records)))
            or len(records) % per_group):
        raise ValueError("rollout 请求 ID 必须完整、唯一、连续，且组不能缺成员")
    rows = []
    for record in records:
        offsets = record["token_delivery_offsets_s"]
        preemptions = record.get("num_preemptions")
        if type(preemptions) is not int or preemptions < 0:
            raise ValueError("缺少有效的逐请求抢占计数，不能推断受影响集合")
        if (any(not math.isfinite(x) for x in offsets)
                or any(b < a for a, b in pairwise(offsets))):
            raise ValueError("交付时刻必须为有限、单调不减的数值")
        arrival, completed = record["planned_arrival_s"], record["completed_at_s"]
        if not math.isfinite(arrival) or (completed is not None and (
                not math.isfinite(completed) or completed < arrival)):
            raise ValueError("请求到达或完成时刻非法")
        if completed is not None and (record.get("timed_out") or not offsets):
            raise ValueError("超时或没有交付记录的请求不能标记为完成")
        primary = _stall_profile(offsets, STALL_THRESHOLD_S)
        rows.append({"request_id": record["request_id"], "planned_arrival_s": arrival,
                     "completed_at_s": completed, "num_output_tokens": record["num_output_tokens"],
                     "num_preemptions": preemptions,
                     "ttft_s": offsets[0] - arrival if offsets else None,
                     "total_stall_s": primary["excess_s"],
                     "stall_wall_s": primary["wall_s"],
                     "stall_episodes": primary["episodes"],
                     "max_gap_s": max((b - a for a, b in pairwise(offsets)), default=0.0),
                     "stall_sensitivity": [_stall_profile(offsets, t) for t in STALL_SENSITIVITY_THRESHOLDS_S]})
    group_latencies = []
    incomplete = sum(r["completed_at_s"] is None for r in rows)
    for offset in range(0, len(rows), per_group):
        group = rows[offset:offset + per_group]
        if len({r["planned_arrival_s"] for r in group}) != 1:
            raise ValueError("同一题的 rollout 必须同时到达")
        if not incomplete:
            group_latencies.append(max(r["completed_at_s"] for r in group) - group[0]["planned_arrival_s"])
    return {"stall_threshold_s": STALL_THRESHOLD_S,
            "stall_sensitivity_thresholds_s": list(STALL_SENSITIVITY_THRESHOLDS_S),
            "per_group": per_group, "incomplete": incomplete, "requests": rows,
            "group_latency_s": group_latencies if not incomplete else None,
            "group_latency_p50_s": statistics.median(group_latencies) if group_latencies else None,
            "last_completion_s": max(r["completed_at_s"] for r in rows) if not incomplete else None}


def compare(cells):
    """先固定同 seed 四臂被抢占 ID 的并集，再计算每臂停顿，禁止各自挑子集。"""
    grouped = {}
    for cell in cells:
        if cell["table"] != "table3_pressure":
            continue
        key = cell["scenario"], cell["seed"]
        arm = cell["arm"]
        if cell.get("status") != "ok" or arm in grouped.setdefault(key, {}):
            raise ValueError("rollout 存在失败或重复的格，拒绝出表")
        grouped[key][arm] = cell
    if not grouped:
        raise ValueError("没有 rollout 结果")
    comparisons = []
    for (scenario, seed), arms in sorted(grouped.items()):
        if set(arms) != set(ARMS):
            raise ValueError("rollout 必须保留全部四臂，不能丢弃失败格")
        observed = {a: c["observation"]["rollout_metrics"] for a, c in arms.items()}
        if any(o["incomplete"] for o in observed.values()):
            raise ValueError("存在未完成请求，拒绝报告完整批次收益")
        if any(o["stall_threshold_s"] != STALL_THRESHOLD_S for o in observed.values()):
            raise ValueError("停顿阈值不一致")
        if any(o.get("stall_sensitivity_thresholds_s") != list(STALL_SENSITIVITY_THRESHOLDS_S)
               for o in observed.values()):
            raise ValueError("缺少停顿段数与原始断流指标或阈值档位不一致；旧结果须先用 records 重新 observe")
        requests = {a: {r["request_id"]: r for r in o["requests"]} for a, o in observed.items()}
        ids = set(requests[ARMS[0]])
        if any(set(r) != ids for r in requests.values()):
            raise ValueError("四臂请求集合不同，拒绝配对")
        identity = ("planned_arrival_s", "num_output_tokens")
        for rid in ids:
            if any(any(requests[a][rid][k] != requests[ARMS[0]][rid][k] for k in identity) for a in ARMS):
                raise ValueError("四臂到达时刻或冻结输出长度不同")
        if len({o["per_group"] for o in observed.values()}) != 1:
            raise ValueError("四臂分组方式不同")
        union = sorted(rid for rid in ids if any(requests[a][rid]["num_preemptions"] > 0 for a in ARMS))
        summaries = {}
        for arm in ARMS:
            obs = arms[arm]["observation"]
            if arm.startswith("hybrid_swap") and obs.get("run_swap_overflow_recompute") != 0:
                raise ValueError("swap 退回重算，不能视为纯 swap 对照")
            affected = [requests[arm][rid] for rid in union]
            summaries[arm] = {
                "affected_stall_sum_s": sum(r["total_stall_s"] for r in affected),
                "affected_stall_wall_s": sum(r["stall_wall_s"] for r in affected),
                "affected_stall_episodes": sum(r["stall_episodes"] for r in affected),
                "stall_sensitivity": [
                    {"threshold_s": t, **{k: sum(r["stall_sensitivity"][i][k] for r in affected)
                                          for k in ("episodes", "wall_s", "excess_s")}}
                    for i, t in enumerate(STALL_SENSITIVITY_THRESHOLDS_S)],
                # 先取每条请求的最长单次中断，再在受影响请求间取分位；总等待相近时它反映等待是否被切碎。
                "affected_max_gap_s": _nearest_rank_summary([r["max_gap_s"] for r in affected]),
                "group_latency_p50_s": observed[arm]["group_latency_p50_s"],
                "last_completion_s": observed[arm]["last_completion_s"],
                "group_latency_s": observed[arm]["group_latency_s"],
                "ttft_s": [r["ttft_s"] for r in observed[arm]["requests"]],
                **{k: obs.get(k) for k in ("run_preemptions", "run_swap_preemptions",
                                          "run_recomputed_prefill_tokens", "run_repeat_preemptions",
                                          "run_repeat_preemptions_no_progress", "run_swap_release_waits",
                                          "run_swap_restore_reused_blocks", "run_swap_restore_h2d_blocks",
                                          "run_prefill_tokens", "run_empty_steps", "run_empty_step_time_s",
                                          "run_batch_size_histogram", "run_swap_out_bytes", "run_swap_in_bytes")},
            }
        comparisons.append({"scenario": scenario, "seed": seed, "affected_ids": union,
                            "affected_requests": len(union), "arms": summaries,
                            "stall_reduction": _reduction(summaries, "affected_stall_sum_s"),
                            "stall_wall_reduction": _reduction(summaries, "affected_stall_wall_s")})
    return {"stall_threshold_s": STALL_THRESHOLD_S,
            "stall_sensitivity_thresholds_s": list(STALL_SENSITIVITY_THRESHOLDS_S),
            "comparisons": comparisons,
            "median_stall_reduction": _median([r["stall_reduction"] for r in comparisons]),
            "median_stall_wall_reduction": _median([r["stall_wall_reduction"] for r in comparisons])}


def _reduction(summaries, key):
    """Swap + 水位相对重算 + 水位的降幅；基线为 0 时无定义。"""
    baseline = summaries["recompute_watermark"][key]
    return (baseline - summaries["hybrid_swap_watermark"][key]) / baseline if baseline else None


def _nearest_rank_summary(values):
    if not values:
        return None
    ordered = sorted(values)

    def rank(q):
        return ordered[max(math.ceil(q * len(ordered)) - 1, 0)]

    return {"p50": rank(0.5), "p90": rank(0.9), "max": ordered[-1]}


def _median(values):
    return statistics.median(values) if all(x is not None for x in values) else None


def load_prompts(parquet, model, cfg):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if sha256_file(parquet) != cfg['dataset']['parquet_sha256']:
        raise ValueError('DAPO parquet fingerprint mismatch')
    ids = cfg['selected_indices']
    prompts = {}
    tokenizer = AutoTokenizer.from_pretrained(model)
    # Only the selected rows are needed; decoding the full parquet can exhaust CPU RAM.
    batches = pq.ParquetFile(parquet).iter_batches(batch_size=128, columns=['prompt', 'extra_info'], use_threads=False)
    for row in (r for batch in batches for r in batch.to_pylist()):
        extra = row['extra_info']
        index = (ast.literal_eval(extra) if isinstance(extra, str) else extra)['index']
        if index in ids and index not in prompts:
            prompt = row['prompt']
            messages = ast.literal_eval(prompt) if isinstance(prompt, str) else prompt
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompts[index] = tokenizer(text, add_special_tokens=False)['input_ids']
            if len(prompts) == len(ids):
                break
    return [{"prompt_index": i, "dapo_index": index, "token_ids": prompts[index]} for i, index in enumerate(ids)]


def requests(prompts, cfg):
    if fingerprint_dataset(prompts) != cfg['token_fingerprint']:
        raise ValueError('tokenizer or input changed; cannot reuse frozen lengths')
    group, lengths = cfg['per_group'], cfg['lengths']
    if len(lengths) != len(prompts) * group or any(type(n) is not int or not 1 <= n <= 8192 for n in lengths):
        raise ValueError('invalid frozen lengths')
    arrivals = group_arrivals(len(prompts), cfg['group_interarrival_s'], cfg['seed'])
    return [Request(arrivals[i//group], prompts[i//group]['token_ids'], n) for i,n in enumerate(lengths)]


def make_plan(args, cfg):
    return requests(load_prompts(args.parquet, args.model, cfg), cfg), 512, 0.0, 3600


def summarize(rows, counters, cfg):
    return {"table": 'table3_pressure', "scenario": 'stagger', "seed": cfg['seed'], "observation": {
        **counters, 'rollout_metrics': observe(rows, cfg['per_group'], expected=len(cfg['lengths']))}}


if __name__ == '__main__':
    cli = parser('preemption')
    cli.add_argument('--parquet', required=True, type=Path)
    run('preemption', cli.parse_args(), make_plan, summarize, compare)
