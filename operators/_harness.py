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

import torch

__all__ = ["Case", "Report", "relative_error", "make_arg_parser", "time_op", "print_manifest"]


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
