"""汇总 parity/recovery/fidelity 到 artifacts/quant-eval/：manifest.json + summary.md。"""
import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def collect_env() -> dict:
    import torch

    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }


def render_summary_md(parity: dict, recovery: dict, fidelity: dict) -> str:
    lines = [
        "## W8A8 Accuracy Validation", "",
        "评测走真实 nano-vllm W8A8 路径："
        "`quantization=\"w8a8\" → 激活量化 → int8_gemm`，非反量化 oracle。", "",
        f"适配器 parity（vs HF 后端，tol={parity.get('tol')}）："
        f"{'通过' if parity.get('passed') else '未通过'}", "",
        "| Task | Metric | FP16 | W8A8 | Δ | Recovery |",
        "|---|---|--:|--:|--:|--:|",
    ]
    for r in recovery["rows"]:
        lines.append(
            f"| {r['task']} | {r['metric']} | {r['fp16']:.3f} | {r['w8a8']:.3f} "
            f"| {r['delta']:+.3f} | {r['recovery']:.1f}% |"
        )
    lines += [
        f"| Macro | — | — | — | — | {recovery['macro_recovery']:.1f}% |", "",
        f"数值保真度：mean KL={fidelity['mean_kl']:.4f}，p95 KL={fidelity['p95_kl']:.4f}，"
        f"top-1 一致率={fidelity['top1_agreement']:.3f}", "",
    ]
    if recovery.get("sampled"):
        lines.append(
            f"> profile={recovery.get('profile')}：sampled evaluation（抽样结果），"
            "非完整社区 benchmark 分数。"
        )
    return "\n".join(lines)


def write_manifest(env: dict, extra: dict, out_dir: str) -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "manifest.json"
    path.write_text(json.dumps({**env, **extra}, ensure_ascii=False, indent=2), "utf-8")
    return str(path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parity", type=Path, required=True)
    p.add_argument("--recovery", type=Path, required=True)
    p.add_argument("--fidelity", type=Path, required=True)
    p.add_argument("--out", default="artifacts/quant-eval")
    args = p.parse_args()

    parity = json.loads(args.parity.read_text("utf-8"))
    recovery = json.loads(args.recovery.read_text("utf-8"))
    fidelity = json.loads(args.fidelity.read_text("utf-8"))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.md").write_text(
        render_summary_md(parity, recovery, fidelity), "utf-8"
    )
    write_manifest(collect_env(), {"seed": 1234, "profile": recovery.get("profile")}, args.out)
    print(f"[report] 写入 {args.out}/summary.md 与 manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
