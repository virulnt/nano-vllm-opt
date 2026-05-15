"""operator-local test/benchmark 的公共骨架。

只做三件事：收集用例结果、按 backend 分组打印、决定退出码。刻意保持极薄——它不是测试
框架，`tests/` 下的 pytest 才是门禁；这里的入口是为了让单个算子能脱离引擎独立运行。

一条纪律写死在这里：**缺 GPU 或缺 CUDA extension 不算通过**。把环境缺失静默降级成
"全部跳过、退出码 0"，会让 CI 和人眼都读到一个假的绿色。跳过会被单独计数，并让
`main()` 返回非零退出码，除非显式传 `--allow-skip`。
"""

from __future__ import annotations

import argparse
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

__all__ = [
    "Case", "Report", "relative_error", "make_arg_parser", "time_op", "print_manifest",
    "add_plot_arg", "plot_benchmark",
]


@dataclass
class Case:
    """单条对拍结果。

    Attributes:
        name: 用例名，应当能读出 backend、dtype、shape 与被测边界。
        error: 实测误差（通常是相对最大绝对误差）。
        tol: 判定门限。
        detail: 附加信息，例如 LSB 差异计数或路径断言结果。
    """

    name: str
    error: float
    tol: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.error <= self.tol


@dataclass
class Report:
    """收集一个 operator 的全部用例。"""

    title: str
    cases: list[Case] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def add(self, name: str, error: float, tol: float, detail: str = "") -> Case:
        case = Case(name, float(error), float(tol), detail)
        self.cases.append(case)
        status = "PASS" if case.passed else "FAIL"
        suffix = f"  {case.detail}" if case.detail else ""
        print(f"  [{status}] {name:<62s} err={case.error:.3e} tol={case.tol:.1e}{suffix}")
        return case

    def skip(self, reason: str) -> None:
        self.skips.append(reason)
        print(f"  [SKIP] {reason}")

    def section(self, name: str) -> None:
        print(f"\n--- {name} ---")

    def guard(self, name: str) -> "_Guard":
        """把一组用例包起来，异常记为 ERROR 而不是让整个入口中断。"""
        return _Guard(self, name)

    @property
    def failed(self) -> list[Case]:
        return [c for c in self.cases if not c.passed]

    def summary(self, allow_skip: bool) -> int:
        print(f"\n===== {self.title} =====")
        print(f"  cases   : {len(self.cases)}")
        print(f"  failed  : {len(self.failed)}")
        print(f"  errors  : {len(self.errors)}")
        print(f"  skipped : {len(self.skips)}")
        for case in self.failed:
            print(f"  FAIL {case.name}: err={case.error:.3e} > tol={case.tol:.1e}")
        for err in self.errors:
            print(f"  ERROR {err}")
        for reason in self.skips:
            print(f"  SKIP {reason}")

        if self.failed or self.errors:
            return 1
        if self.skips and not allow_skip:
            print("\n  跳过项未被验证；确认这是预期的环境限制后再加 --allow-skip。")
            return 2
        print("\n  ALL PASS")
        return 0


class _Guard:
    def __init__(self, report: Report, name: str) -> None:
        self._report = report
        self._name = name

    def __enter__(self) -> Report:
        self._report.section(self._name)
        return self._report

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            return False
        self._report.errors.append(f"{self._name}: {exc_type.__name__}: {exc}")
        print(f"  [ERROR] {self._name}: {exc_type.__name__}: {exc}")
        traceback.print_exc()
        return True


def relative_error(got: torch.Tensor, expected: torch.Tensor) -> float:
    """按参考值量级归一的最大绝对误差。

    直接比 max_abs_error 会让不同 shape/dtype 的门限没法统一：输出规模随 head_dim 和
    序列长度变化。除以 ``max|expected|`` 后，门限只反映相对精度，可以跨用例复用。
    """
    got_f = got.float()
    exp_f = expected.float()
    denominator = exp_f.abs().max().clamp_min(1e-6)
    return float((got_f - exp_f).abs().max() / denominator)


def environment_manifest() -> dict[str, str]:
    """记录一次 benchmark 的环境。

    没有 manifest 的性能数字不可复现，也没法判断两批结果能不能拼到一张表里
    （见 `.claude/rules/docs-results.md`）。
    """
    import platform

    manifest = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "python": platform.python_version(),
    }
    try:
        import triton

        manifest["triton"] = triton.__version__
    except ImportError:  # pragma: no cover - Triton 是必装依赖，这里只是不让 manifest 崩
        manifest["triton"] = "unavailable"
    return manifest


def time_op(fn, warmup: int = 20, repeat: int = 100) -> dict[str, float]:
    """测一个 GPU 算子的稳态延迟，返回中位数与 P90（毫秒）。

    纪律：

    * 调用方必须**在计时前**完成 extension 编译与 Triton autotune。首次 JIT 可能是
      稳态的几百倍，混进来会得到一个漂亮但假的加速比。这里的 warmup 只负责让时钟、
      缓存和 kernel 选择稳定下来，不负责替代预编译。
    * 每次迭代用独立的 CUDA event 计时，取中位数与 P90 而不是平均值——GPU 上偶发的
      长尾（时钟波动、其他进程）会把平均值拉偏，中位数更能代表稳态。
    """
    fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))

    samples.sort()
    return {
        "median_ms": samples[len(samples) // 2],
        "p90_ms": samples[min(int(len(samples) * 0.9), len(samples) - 1)],
        "min_ms": samples[0],
        "samples": float(len(samples)),
    }


def print_manifest(title: str, warmup: int, repeat: int) -> None:
    print(f"===== {title} =====")
    for key, value in environment_manifest().items():
        print(f"  {key:8s}: {value}")
    print(f"  warmup  : {warmup}")
    print(f"  repeat  : {repeat}")
    print("  统计量  : median / P90（每次迭代独立 CUDA event 计时）")
    print("  说明    : extension 编译与 Triton autotune 已在计时前完成，不计入稳态\n")


def make_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--backends",
        default="pytorch,triton,cuda",
        help="逗号分隔的 backend 列表；用于在缺 CUTLASS 的机器上只跑 pytorch,triton",
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="允许存在跳过项时仍返回 0；默认跳过会返回退出码 2，避免假绿",
    )
    return parser


def selected(args: argparse.Namespace) -> set[str]:
    return {name.strip() for name in args.backends.split(",") if name.strip()}


def dtype_tag(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]


def require_cuda(report: Report) -> bool:
    if not torch.cuda.is_available():
        report.skip("没有可用的 CUDA 设备，无法验证任何 GPU backend")
        return False
    return True


def try_load(report: Report, loader: Callable[[], object], label: str) -> bool:
    """尝试加载 CUDA extension；失败记为 SKIP 并带上原因。"""
    try:
        loader()
    except Exception as exc:  # noqa: BLE001 - 这里要把构建失败原样报给使用者
        report.skip(f"{label} 不可用：{type(exc).__name__}: {exc}")
        return False
    return True


def add_plot_arg(parser: argparse.ArgumentParser) -> None:
    """给 benchmark 入口加 `--plot` 开关；默认关闭，配合 `plot_benchmark` 使用。"""
    parser.add_argument(
        "--plot", action="store_true",
        help="额外画多 backend 折线图，存到 benchmark_results.png（需要 "
             "matplotlib/pandas/seaborn，本项目主依赖不含它们）",
    )


def plot_benchmark(
    records: list[dict],
    *,
    x: str,
    y: str,
    hue: str,
    png_path: str | Path,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    facet: str | None = None,
    xscale_log2: bool = True,
) -> None:
    """通用的多 backend 折线图：可选按 `facet` 列分面，折线尾端标 `hue` 名代替图例。

    样式与"尾端标名代替图例"的手法参考同一作者维护的另一个仓库
    `gpu-kernel-cookbook/operators/sgemm/benchmark.py`（纯风格参考，无代码/数据依赖）：
    fivethirtyeight + seaborn-v0_8-talk 底色、log2 x 轴、单色系区分 hue。

    每个 operator 的 benchmark.py 只负责把 `time_op` 的结果整理成 `records`
    （一条记录一个 dict，至少含 `x`/`y`/`hue`，可选 `facet` 列），具体指标（延迟、
    带宽、TFLOPs/s）与采样形状仍由各自决定——这里只统一渲染逻辑，不统一语义。

    matplotlib/pandas/seaborn 不在项目主依赖里，只在调用这个函数时才 import；
    缺依赖会报清晰的错误而不是让整个基准跑到一半失败。

    Args:
        records: 每条一个 dict，至少含 `x`/`y`/`hue` 三个 key（`facet` 给定时还需该 key）。
        x: x 轴列名，需要是数值（用于 log2 定位刻度）。
        y: y 轴列名。
        hue: 分组着色的列名（通常是 backend 名）。
        png_path: 输出文件路径。
        title: 图标题（建议带 GPU 型号，调用方自行拼接）。
        xlabel: x 轴标签；facet 面板复用同一个标签。
        ylabel: y 轴标签；只标在最左侧面板，其余面板留空避免重复。
        facet: 可选的分面列名；为 None 时只画一张图。分面存在的理由：facet 维度
            通常代表"算得多满"（如 GEMM 的 K），把不同档位叠进同一张图会让"这个
            backend 更快"和"这一档算得更满"混在一起，误导读图。
        xscale_log2: x 轴是否用 log2 刻度；批大小/序列长度这类几何增长的扫描
            维度适合 log2，均匀线性扫描应传 False。
    """
    try:
        import matplotlib
        import pandas as pd
        import seaborn as sn
    except ImportError as exc:
        raise RuntimeError(
            "画图需要 matplotlib/pandas/seaborn，本项目主依赖不含它们，请先 "
            "`uv pip install matplotlib pandas seaborn`（或等价方式）安装"
        ) from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.style.use("fivethirtyeight")
    matplotlib.style.use("seaborn-v0_8-talk")
    matplotlib.rcParams["font.family"] = "monospace"
    matplotlib.rcParams["figure.dpi"] = 200
    plt.rcParams["savefig.facecolor"] = "white"

    df = pd.DataFrame(records)
    hues = sorted(df[hue].unique())
    colors = sn.color_palette("husl", len(hues))
    cmap = dict(zip(hues, colors))
    facets = sorted(df[facet].unique()) if facet else [None]

    fig, axes = plt.subplots(1, len(facets), figsize=(9 * len(facets), 8), sharey=True)
    axes = [axes] if len(facets) == 1 else list(axes)

    for ax, f in zip(axes, facets):
        sub = df if f is None else df[df[facet] == f]
        sn.lineplot(data=sub, x=x, y=y, hue=hue, palette=cmap, ax=ax, legend=False)
        sn.scatterplot(data=sub, x=x, y=y, hue=hue, palette=cmap, ax=ax, legend=False)

        if xscale_log2:
            ax.set_xscale("log", base=2)
        xs = sorted(sub[x].unique())
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in xs], rotation=45, ha="right", rotation_mode="anchor")
        if f is not None:
            ax.set_title(f"{facet}={f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel if ax is axes[0] else "")

        # 把 hue 名标在各自曲线末端，替代图例（同 sgemm 的做法）。sgemm 的 12 条曲线
        # 末端天然拉开了量级差距，直接摆不会重叠；这里的 backend 数更少、有些又贴得
        # 很近（比如同一 backend 的 +res 变体），原样照搬会把标签叠成一团看不清，
        # 所以按纵坐标排序后做一遍最小间距的贪心错开，只挪标签、不挪曲线本身。
        span = sub[y].max()
        min_gap = span * 0.15
        tails = []
        for h in hues:
            line = sub[sub[hue] == h]
            if line.empty:
                continue
            tail = line.sort_values(x).iloc[-1]
            tails.append((float(tail[y]), h, float(tail[x])))
        tails.sort()
        for i in range(1, len(tails)):
            prev_y = tails[i - 1][0]
            if tails[i][0] - prev_y < min_gap:
                tails[i] = (prev_y + min_gap, tails[i][1], tails[i][2])
        for label_y, h, tail_x in tails:
            ax.text(tail_x, label_y + span * 0.02, h, color=cmap[h],
                   horizontalalignment="left", weight="medium")
        ax.set_xlim(right=sub[x].max() * 2.5)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png_path)
    print(f"\nSaved plot: {png_path}")
