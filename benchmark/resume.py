"""简历项目指标的输入准备与只读汇总；测量仍由 experiments 和两套微基准执行。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import summary
from benchmark.rollout_metrics import ARMS, compare

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "benchmark/resume-9b.json"


def token_fingerprint(workload):
    from benchmark.protocol import fingerprint_dataset

    return fingerprint_dataset({k: row[k] for k in ("prompt_index", "dapo_index", "token_ids")}
                               for row in workload["prompts"])


def bind_lengths(workload, recipe, workload_sha256):
    """历史自然长度只能绑定原题目的同一 token 序列，tokenizer 漂移时拒绝沿用。"""
    if token_fingerprint(workload) != recipe["token_fingerprint"]:
        raise ValueError("tokenizer/chat template 与历史 token 指纹不同，不能沿用冻结长度")
    expected = len(workload["prompts"]) * workload["rollouts_per_prompt"]
    lengths, reasons = recipe["lengths"], recipe["finish_reasons"]
    if (len(lengths) != expected or len(reasons) != expected
            or any(type(n) is not int or not 1 <= n <= workload["max_new_tokens"] for n in lengths)
            or any(reason not in ("stop", "length") for reason in reasons)):
        raise ValueError("冻结长度不完整、非法或含截尾样本")
    return {"workload_sha256": workload_sha256, "lengths": lengths, "finish_reasons": reasons}


def apply_mtp_profile(config, mtp_model):
    artifact = Path(mtp_model).expanduser().resolve()
    if not (artifact / "mtp.safetensors").is_file():
        raise FileNotFoundError(artifact / "mtp.safetensors")
    profile = json.loads((ROOT / "benchmark/resume-mtp-9b.json").read_text())
    config["batch_id"] = profile["batch_id"]
    matrix = config["matrix"]
    for table in matrix.values():
        table["engine_overrides"].update(profile["engine_overrides"], mtp_model=str(artifact))
    capacity = matrix["tableA_capacity"]
    capacity.update(arm_set="mtp_capacity", arms=profile["capacity_arms"], baseline_arm="bf16_fp8kv")
    capacity["engine_overrides"]["max_num_seqs"] = profile["capacity_seqs"]
    matrix["table2"]["workload"]["max_num_seqs"] = profile["prefix_seqs"]
    matrix["table3_pressure"]["workload"]["max_num_seqs"] = profile["rollout_seqs"]


def prepare(bf16_model, fp8_model, out, *, parquet=None, offline=False, mtp_model=None):
    from benchmark.prepare_9b import _download, _ensure_file
    from benchmark.protocol import write_json_atomic
    from benchmark.rollout_workload import build, file_sha256

    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"输入目录已存在，拒绝覆盖：{out}")
    bf16_model, fp8_model = (Path(p).expanduser().resolve() for p in (bf16_model, fp8_model))
    for model in (bf16_model, fp8_model):
        if not model.is_dir():
            raise FileNotFoundError(f"请先准备模型目录：{model}")
        model_config = json.loads((model / "config.json").read_text())
        text_config = model_config.get("text_config", model_config)
        if text_config.get("hidden_size") != 4096 or text_config.get("num_hidden_layers") != 32:
            raise ValueError(f"本 recipe 固定 Qwen3.5-9B 几何，模型配置不匹配：{model}")
    config = json.loads(RECIPE.read_text())
    if mtp_model is not None:
        apply_mtp_profile(config, mtp_model)
    recipe = config["metadata"]["rollout_recipe"]
    explicit_parquet = parquet is not None
    parquet = Path(parquet or ROOT / "data/dapo/dapo-math-17k.parquet").expanduser()
    if not parquet.is_file():
        if offline or explicit_parquet:
            raise FileNotFoundError(parquet)
        from huggingface_hub import HfApi, hf_hub_download

        dataset = recipe["dataset"]
        files = HfApi().list_repo_files(dataset["repo"], repo_type="dataset", revision=dataset["revision"])
        candidates = [name for name in files if name.endswith(".parquet")]
        if len(candidates) != 1:
            raise ValueError("DAPO revision 不止一个 parquet，请用 --parquet 指定 SHA256 匹配的文件")
        parquet = Path(hf_hub_download(dataset["repo"], candidates[0], repo_type="dataset",
                                       revision=dataset["revision"]))
    if file_sha256(parquet) != recipe["dataset"]["parquet_sha256"]:
        raise ValueError("DAPO parquet 指纹与历史输入不同")
    workload = build(parquet, fp8_model, seed=recipe["seed"], num_prompts=len(recipe["selected_indices"]),
                     rollouts_per_prompt=16, max_new_tokens=8192, selected_indices=recipe["selected_indices"])
    # 在创建输出目录和绑定长度前验证 token，避免把错误 tokenizer 的负载留作可用输入。
    bind_lengths(workload, recipe, "")
    trace = config["matrix"]["table2"]["workload"]
    trace_path = (ROOT / trace["trace_path"]).resolve()
    url = trace["trace_url"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
    _ensure_file(trace_path, trace["trace_sha256"], lambda: _download(url), offline=offline)
    out.mkdir(parents=True)
    workload_path, lengths_path = out / "workload.json", out / "lengths.json"
    write_json_atomic(workload_path, workload)
    write_json_atomic(lengths_path, bind_lengths(workload, recipe, file_sha256(workload_path)))
    config["models"] = {"bf16_model": str(bf16_model), "fp8_model": str(fp8_model)}
    trace["trace_path"] = str(trace_path)
    pressure = config["matrix"]["table3_pressure"]["workload"]
    pressure.update(rollout_file=str(workload_path), rollout_sha256=file_sha256(workload_path),
                    rollout_lengths_file=str(lengths_path), rollout_lengths_sha256=file_sha256(lengths_path))
    path = out / "resume-9b-local.json"
    write_json_atomic(path, config)
    print(f"输入指纹校验通过：{path}")
    return path


def _load_micro(path, kind):
    """微基准不能以部分运行或删掉回退形状的表替代完整矩阵。"""
    from benchmark.protocol import RunManifest, manifest_path_for

    path = Path(path)
    manifest = RunManifest.from_json(json.loads(manifest_path_for(path).read_text()))
    if not manifest.is_official:
        raise ValueError(f"{kind} manifest 缺少正式实验身份：{manifest.missing_for_official()}")
    result = json.loads(path.read_text())
    if result.get("status") != "complete":
        raise ValueError(f"{kind} 微基准未完成")
    if kind == "gemm":
        from benchmark.gemm_tensorwise_bench import summarize

        calculated = summarize(result["rows"])
        if calculated != result["summary"]:
            raise ValueError("GEMM 汇总与逐形状结果不一致")
    else:
        from benchmark.gdn_decode_core_bench import ARMS as GDN_ARMS
        from benchmark.gdn_decode_core_bench import BATCHES, HISTORICAL_ARMS, sample_stats

        # 由记录批次的配置确定完整矩阵，不能把历史四臂缺一格当成新的三臂结果。
        arms = tuple(manifest.benchmark_config["arms"])
        if arms not in (GDN_ARMS, HISTORICAL_ARMS):
            raise ValueError("GDN 微基准 manifest 中的对照臂不受支持")
        rows = result["rows"]
        expected = {(b, a) for b in BATCHES for a in arms}
        if len(rows) != len(expected) or {(r["batch"], r["arm"]) for r in rows} != expected:
            raise ValueError("GDN 微基准缺失或重复形状")
        for row in rows:
            stats = sample_stats(row["samples_us_per_layer"])
            if any(row[k] != value for k, value in stats.items()):
                raise ValueError("GDN 汇总与逐样本结果不一致")
    return result


def render(batch, *, gemm=None, gdn=None):
    """只读已有结果；不加载模型、不重新跑 GPU，也不以目标数字作为通过条件。"""
    batch = Path(batch)
    checked = summary.summarize(batch, phase="pilot")
    if not checked["headline_allowed"]:
        raise ValueError("批次不可比较：" + "; ".join(checked["blockers"]))
    cells = summary.load_cells(batch)
    rollout = compare(cells)
    lines = ["# 简历项目指标：本批次实测", "", "不是 README 历史数字的重新认证。", "",
             "## 权重与运行时容量", "",
             "| 路径 | 权重 GiB | KV token 容量 | GDN 活动池 MiB |",
             "| --- | ---: | ---: | ---: |"]
    for cell in cells:
        if cell["table"] == "tableA_capacity":
            obs = cell["observation"]
            lines.append(f"| {cell['arm']} | {obs['weight_gib']:.2f} | {obs['kv_tokens_capacity']:,} | "
                         f"{obs['hybrid_state_allocation']['active_bytes'] / 2**20:.2f} |")
    lines.extend(["", "## 混合前缀缓存", "", "| 场景 / seed | 路径 | TTFT p50 | TTFT p95 |",
                  "| --- | --- | ---: | ---: |"])
    for cell in cells:
        if cell["table"] == "table2":
            obs = cell["observation"]
            lines.append(f"| {cell['scenario']} / {cell['seed']} | {cell['arm']} | "
                         f"{obs['ttft_p50_s']:.2f} s | {obs['ttft_p95_s']:.2f} s |")
    lines.extend(["", "## 请求抢占与恢复", "",
                  "停顿 = 相邻 token 交付间隔超过 1 s 的部分之和，包含调度干扰，不是纯传输开销。", ""])
    for pair in rollout["comparisons"]:
        lines.extend([(f"场景 {pair['scenario']} / seed {pair['seed']}：四臂抢占 ID 并集 "
                       f"{pair['affected_requests']} 条。"), "",
                      "| 路径 | 被抢占集合停顿总和 | 组时延 p50 | 最后完成 | 重算 token |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for arm in ARMS:
            row = pair["arms"][arm]
            lines.append(f"| {arm} | {row['affected_stall_sum_s']:.1f} s | "
                         f"{row['group_latency_p50_s']:.1f} s | {row['last_completion_s']:.1f} s | "
                         f"{row['run_recomputed_prefill_tokens']:,} |")
        reduction = pair["stall_reduction"]
        lines.append("\n换出 + 水位相对重算 + 水位：" + (
            f"累计停顿降低 {reduction * 100:.2f}%。" if reduction is not None else "基线停顿为零，降幅无定义。"))
    micros = {}
    if gemm:
        micros["gemm"] = _load_micro(gemm, "gemm")
        lines.extend(["", "## Tensorwise FP8 GEMM", ""])
        for scenario, row in micros["gemm"]["summary"].items():
            lines.append(f"- {scenario}：{row['cases']} 个形状，几何平均加速 {row['geomean_speedup']:.4f}x。")
        lines.append("基线为 torch._scaled_mm scalar-scale 默认算法；使用 cuBLASLt 名称前核对保留的 kernel_names。")
    if gdn:
        micros["gdn"] = _load_micro(gdn, "gdn")
        lines.extend(["", "## GDN decode core", "", "| Batch | 路径 | 中位数 µs/层 | 样本数 |",
                      "| ---: | --- | ---: | ---: |"])
        for row in micros["gdn"]["rows"]:
            lines.append(f"| {row['batch']} | {row['arm']} | {row['median_us']:.2f} | {row['n']} |")
        lines.append("\n不同递归状态精度的对照不代表同精度算法或模型级加速。")
    from benchmark.protocol import write_json_atomic

    report = {"rollout": rollout, "microbenchmarks": micros, "warnings": checked["warnings"],
              "frozen_fingerprint": cells[0]["frozen_fingerprint"],
              "source_index": summary.load_index(batch, "pilot"),
              "micro_sources": {kind: {"path": str(path), "sha256": summary.file_sha256(path)}
                                for kind, path in (("gemm", gemm), ("gdn", gdn)) if path}}
    write_json_atomic(batch / "resume-summary.json", report)
    text = "\n".join(lines) + "\n"
    (batch / "resume-tables.md").write_text(text)
    print(text)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare", help="准备固定题目、历史自然长度与 Mooncake trace")
    make.add_argument("--bf16-model", required=True)
    make.add_argument("--fp8-model", required=True)
    make.add_argument("--mtp-model", type=Path, help="生成独立的 5090 MTP-on pilot 配置")
    make.add_argument("--parquet", type=Path)
    make.add_argument("--offline", action="store_true")
    make.add_argument("--out", type=Path, required=True, help="新的输入目录")
    report = sub.add_parser("render", help="只读汇总已落盘的本批次结果")
    report.add_argument("--batch", type=Path, required=True)
    report.add_argument("--gemm", type=Path, help="gemm_tensorwise_bench 的 summary.json")
    report.add_argument("--gdn", type=Path, help="gdn_decode_core_bench 的结果 JSON")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.bf16_model, args.fp8_model, args.out, parquet=args.parquet, offline=args.offline,
                mtp_model=args.mtp_model)
    else:
        render(args.batch, gemm=args.gemm, gdn=args.gdn)


if __name__ == "__main__":
    main()
