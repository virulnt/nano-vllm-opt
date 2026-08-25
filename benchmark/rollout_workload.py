"""DAPO-Math-17k 长输出 rollout 负载；支持同刻或分组错开到达。

执行形状照 DAPO 官方 recipe（`n_resp_per_prompt=16`、temperature 1.0、thinking 开启），
数据集固定在 HF revision `DAPO_REVISION`，parquet 内容 sha256 写进负载文件。parquet 里同一道题
重复存了约 100 行，这里按 prompt 内容去重、按 `extra_info.index` 排序后用固定 seed 抽样。

两阶段协议：
- 阶段 A（natural）：temperature 1.0 采样、正常 EOS、上限 `max_new_tokens`，记录每条序列的实际
  输出长度——即本模型在真实题目上的自然思考长度；
- 阶段 B（replay）：各臂按阶段 A 冻结的逐序列长度 ignore_eos 重放，保证各臂工作量完全相同，
  不因抢占引起的 token 分叉改变长度。

可选的分组错开到达（`group_arrivals`）：每题的 rollout 作为一组同刻提交，组间隔服从指数分布，
由 cell seed 决定；编排侧计算测量窗口与 worker 生成到达表必须调用同一函数。

`build` 只在本地生成负载文件时运行（需要 pyarrow 与模型 tokenizer）；引擎侧只读生成好的
JSON，不依赖 pyarrow。
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path
from random import Random

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"
DAPO_REVISION = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
ALGORITHM = "dapo-rollout-v1"


def file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def choose_rows(ordered: list[dict], *, seed: int, num_prompts: int, exclude: set[int]) -> list[dict]:
    """先排除已用题目（按 DAPO index），再用固定 seed 抽样；exclude 为空时与原抽样一致。"""
    candidates = [row for row in ordered if row["index"] not in exclude]
    if len(candidates) < num_prompts:
        raise ValueError(f"候选题不足：需要 {num_prompts}，排除后只剩 {len(candidates)}")
    return Random(seed).sample(candidates, num_prompts)


def build(parquet: Path | str, tokenizer_path: Path | str, *, seed: int, num_prompts: int,
          rollouts_per_prompt: int, max_new_tokens: int, exclude: set[int] = frozenset(),
          selected_indices: list[str] | None = None) -> dict:
    """生成负载描述：去重题目 → 固定 seed 抽样 → chat template（thinking 开启）→ token ids。"""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    table = pq.read_table(parquet, columns=["prompt", "reward_model", "extra_info"])
    unique: dict[str, dict] = {}
    def native(value):
        # parquet 列在 pyarrow 下是结构化列表/字典；兼容以字符串存储的版本。
        return ast.literal_eval(value) if isinstance(value, str) else value

    for prompt, reward, extra in zip(*(table.column(name).to_pylist()
                                       for name in ("prompt", "reward_model", "extra_info"))):
        messages = native(prompt)
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key in unique:
            continue
        unique[key] = {"messages": messages, "index": native(extra)["index"],
                       "ground_truth": native(reward)["ground_truth"]}
    ordered = sorted(unique.values(), key=lambda row: row["index"])
    if selected_indices is None:
        chosen = choose_rows(ordered, seed=seed, num_prompts=num_prompts, exclude=set(exclude))
    else:
        # 历史冻结长度只适用于原题目及其顺序，不能重新抽样后沿用。
        by_index = {row["index"]: row for row in ordered}
        if len(selected_indices) != num_prompts or len(set(selected_indices)) != num_prompts:
            raise ValueError("冻结题目 ID 必须完整且唯一")
        chosen = [by_index[index] for index in selected_indices]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    prompts = []
    for prompt_index, row in enumerate(chosen):
        # 先渲染成文本再编码：不同 transformers 版本的 tokenize=True 返回类型不一致。
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids or not all(isinstance(t, int) for t in token_ids):
            raise ValueError(f"题目 {row['index']} 的 token ids 非法")
        prompts.append({"prompt_index": prompt_index, "dapo_index": row["index"],
                        "ground_truth": row["ground_truth"], "token_ids": token_ids})
    return {
        "algorithm": ALGORITHM,
        "dataset": {"repo": DAPO_REPO, "revision": DAPO_REVISION, "parquet_sha256": file_sha256(parquet),
                    "unique_prompts": len(ordered)},
        "seed": seed, "excluded_dapo_indices": sorted(exclude),
        "rollouts_per_prompt": rollouts_per_prompt, "max_new_tokens": max_new_tokens,
        "temperature": 1.0, "enable_thinking": True,
        "tokenizer": str(tokenizer_path),
        "prompts": prompts,
    }


def sequences(workload: dict) -> list[tuple[int, list[int]]]:
    """按提交顺序展开为 (prompt_index, token_ids)：同一题的 rollout 连续提交，与 n>1 采样一致。"""
    return [(prompt["prompt_index"], prompt["token_ids"])
            for prompt in workload["prompts"] for _ in range(workload["rollouts_per_prompt"])]


def freeze_lengths(workload_sha256: str, request_stats: list[dict], expected: int,
                   censored_length: int | None = None) -> dict:
    """从阶段 A 的逐请求统计冻结每条序列的实际输出长度（request_id 即序列下标）。

    `censored_length` 给出时允许未完成的序列：它们只知道「至少生成到收尾时的长度」，按该长度
    （通常是 max_new_tokens）重放并标 `censored`。用于 probe 在压力点收尾后冻结负载：已结束的
    序列取真实长度，其余视为思考未结束。

    Raises:
        ValueError: 序列不全、有未完成请求（且未允许截尾），或输出长度非法。
    """
    by_id = {row["request_id"]: row for row in request_stats}
    if len(by_id) != len(request_stats) or sorted(by_id) != list(range(expected)):
        raise ValueError(f"阶段 A 应有 {expected} 条序列，实际 {len(by_id)} 条")
    lengths, reasons = [], []
    for index in range(expected):
        row = by_id[index]
        tokens = row.get("num_output_tokens")
        if not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f"序列 {index} 输出长度非法：{row}")
        if row.get("e2e_s") is None:
            if censored_length is None:
                raise ValueError(f"序列 {index} 未完成：{row}")
            if censored_length < tokens:
                raise ValueError(f"序列 {index} 已生成 {tokens}，超过截尾长度 {censored_length}")
            lengths.append(censored_length)
            reasons.append("censored")
            continue
        lengths.append(tokens)
        reasons.append(row.get("finish_reason"))
    return {"workload_sha256": workload_sha256, "lengths": lengths, "finish_reasons": reasons}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build", help="从 DAPO parquet 生成负载文件（本地运行）")
    make.add_argument("--parquet", default="data/dapo/dapo-math-17k.parquet")
    make.add_argument("--tokenizer", required=True)
    make.add_argument("--seed", type=int, default=20260929)
    make.add_argument("--num-prompts", type=int, default=32)
    make.add_argument("--rollouts-per-prompt", type=int, default=16)
    make.add_argument("--max-new-tokens", type=int, default=16384)
    make.add_argument("--exclude-from", action="append", default=[],
                      help="排除这些负载文件已用的题目（按 dapo_index），可重复")
    make.add_argument("--out", required=True)
    freeze = sub.add_parser("freeze", help="从阶段 A 的 pilot 结果冻结逐序列输出长度")
    freeze.add_argument("--workload", required=True)
    freeze.add_argument("--result", required=True, help="阶段 A 那一格的 result.json")
    freeze.add_argument("--out", required=True)
    freeze.add_argument("--allow-censored", action="store_true",
                        help="未完成的序列按 max_new_tokens 重放并标 censored")
    args = parser.parse_args(argv)
    if args.command == "build":
        exclude = {prompt["dapo_index"] for path in args.exclude_from
                   for prompt in json.loads(Path(path).read_text(encoding="utf-8"))["prompts"]}
        workload = build(args.parquet, args.tokenizer, seed=args.seed, num_prompts=args.num_prompts,
                         rollouts_per_prompt=args.rollouts_per_prompt, max_new_tokens=args.max_new_tokens,
                         exclude=exclude)
        Path(args.out).write_text(json.dumps(workload) + "\n", encoding="utf-8")
        lengths = [len(p["token_ids"]) for p in workload["prompts"]]
        print(f"已写 {args.out}：{len(lengths)} 题，prompt token {min(lengths)}–{max(lengths)}，"
              f"sha256 {file_sha256(args.out)}")
    else:
        workload = json.loads(Path(args.workload).read_text(encoding="utf-8"))
        cell = json.loads(Path(args.result).read_text(encoding="utf-8"))
        expected = len(workload["prompts"]) * workload["rollouts_per_prompt"]
        frozen = freeze_lengths(file_sha256(args.workload),
                                cell["observation"]["cohort_request_stats"], expected,
                                censored_length=workload["max_new_tokens"] if args.allow_censored else None)
        Path(args.out).write_text(json.dumps(frozen) + "\n", encoding="utf-8")
        lengths = sorted(frozen["lengths"])
        print(f"已写 {args.out}：{expected} 条，长度 p50 {lengths[len(lengths) // 2]}、最大 {lengths[-1]}，"
              f"撞上限 {sum(r == 'length' for r in frozen['finish_reasons'])} 条，"
              f"截尾 {sum(r == 'censored' for r in frozen['finish_reasons'])} 条，"
              f"sha256 {file_sha256(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
