"""operator-local correctness 入口的公共骨架。

收集独立 backend 对拍结果、按 backend 分组打印并决定退出码。`tests/` 下的 pytest
仍是仓库门禁；此模块只让单个算子可以脱离引擎运行其正确性对拍。

缺 GPU 或缺 CUDA extension 不算通过。跳过会被单独计数并让 `Report.summary()` 返回非零，
除非调用方显式传入 `--allow-skip`。
"""

from __future__ import annotations

import argparse
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

__all__ = [
    "Case",
    "Report",
    "relative_error",
    "make_arg_parser",
    "selected",
    "dtype_tag",
    "require_cuda",
    "try_load",
]


@dataclass
class Case:
    """单条对拍结果。"""

    name: str
    error: float
    tol: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.error <= self.tol


@dataclass
class Report:
    """收集一个 operator 的全部正确性用例。"""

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
        return [case for case in self.cases if not case.passed]

    def summary(self, allow_skip: bool) -> int:
        print(f"\n===== {self.title} =====")
        print(f"  cases   : {len(self.cases)}")
        print(f"  failed  : {len(self.failed)}")
        print(f"  errors  : {len(self.errors)}")
        print(f"  skipped : {len(self.skips)}")
        for case in self.failed:
            print(f"  FAIL {case.name}: err={case.error:.3e} > tol={case.tol:.1e}")
        for error in self.errors:
            print(f"  ERROR {error}")
        for reason in self.skips:
            print(f"  SKIP {reason}")
        if self.failed or self.errors:
            return 1
        if self.skips and not allow_skip:
            print("\n  跳过项未被验证；确认环境限制后再加 --allow-skip。")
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
    """按参考值量级归一的最大绝对误差。"""
    got_f = got.float()
    expected_f = expected.float()
    denominator = expected_f.abs().max().clamp_min(1e-6)
    return float((got_f - expected_f).abs().max() / denominator)


def make_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--backends",
        default="pytorch,triton,cuda",
        help="逗号分隔的 backend 列表；可只跑 pytorch,triton",
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="允许存在跳过项时仍返回 0；默认跳过会返回退出码 2",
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
    except Exception as exc:  # noqa: BLE001 - 要保留构建失败的原始原因
        report.skip(f"{label} 不可用：{type(exc).__name__}: {exc}")
        return False
    return True
