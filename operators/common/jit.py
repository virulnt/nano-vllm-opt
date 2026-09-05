"""各算子族 CUDA extension 的惰性 JIT 加载。

每个族在模块级声明一个 ``LazyCudaExtension``：sources、include 路径、C++ 标准、额外 nvcc
flag 与最低 compute capability 仍由该族持有，这里只统一「进程级单例 + 双检锁 + 当前设备
arch」的加载骨架。CUDA、架构或头文件不满足时显式报错，不回退到其他 backend。
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

__all__ = ["LazyCudaExtension", "cutlass_include_dir"]

_REPO_ROOT = Path(__file__).resolve().parents[2]

PathsOrFactory = Sequence[Path] | Callable[[], Sequence[Path]]


def cutlass_include_dir() -> Path:
    """返回 CUTLASS/CuTe 的 ``include`` 目录。

    查找顺序：``CUTLASS_DIR`` 环境变量 → 仓库内 ``third_party/cutlass``。两者都不存在时
    抛 ``RuntimeError`` 并给出获取方式，不静默跳过 CUDA backend。

    Raises:
        RuntimeError: 找不到 CUTLASS，或找到的目录里缺少 ``cutlass/`` 或 ``cute/`` 头文件。
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("CUTLASS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "third_party" / "cutlass")

    for root in candidates:
        include = root / "include"
        if (include / "cute" / "tensor.hpp").is_file() and (include / "cutlass" / "cutlass.h").is_file():
            return include

    searched = "\n  ".join(str(c) for c in candidates)
    raise RuntimeError(
        "CUTLASS/CuTe headers were not found.\n"
        f"Searched:\n  {searched}\n"
        "Fix it by either:\n"
        "  export CUTLASS_DIR=/path/to/cutlass\n"
        "or\n"
        "  git submodule update --init third_party/cutlass"
    )


class LazyCudaExtension:
    """首次 ``load()`` 时编译或复用磁盘缓存的 torch C++/CUDA extension，之后返回同一模块。

    ``torch.utils.cpp_extension.load`` 自带磁盘缓存，但并发首次调用仍可能重复进入编译，
    所以用锁把它收敛成一次。``include_dirs`` 可以是 callable，用于只在加载时才解析、且解析
    失败应当报错的路径（如 CUTLASS）。

    Args:
        name: extension 模块名，同时是 torch 构建缓存目录名。
        owner: 报错信息里的算子族名，如 ``"operators.kv.cuda"``。
        sources: ``.cu`` / ``.cpp`` 源文件。
        include_dirs: 额外 include 路径，或返回它们的 callable。
        cxx_std: 同时用于 host 与 nvcc 的 ``-std=``。
        extra_cuda_cflags: 追加在 ``-O3 -std=... -gencode=...`` 之后的 nvcc flag。
        min_capability: 最低 ``(major, minor)``；不满足时报 ``capability_reason``。
        capability_reason: 架构不满足时的原因说明，会拼上当前设备的 ``sm_XY``。
    """

    def __init__(
        self,
        *,
        name: str,
        owner: str,
        sources: Sequence[Path],
        include_dirs: PathsOrFactory = (),
        cxx_std: str = "c++17",
        extra_cuda_cflags: Sequence[str] = (),
        min_capability: tuple[int, int] | None = None,
        capability_reason: str = "",
    ) -> None:
        self.name = name
        self.owner = owner
        self._sources = tuple(sources)
        self._include_dirs = include_dirs
        self._cxx_std = cxx_std
        self._extra_cuda_cflags = tuple(extra_cuda_cflags)
        self._min_capability = min_capability
        self._capability_reason = capability_reason
        self._lock = threading.Lock()
        self._module: Any = None

    def load(self, verbose: bool = False) -> Any:
        """编译或复用 extension 并返回模块。

        Raises:
            RuntimeError: 没有 CUDA 设备、compute capability 不足、include 路径解析失败，
                或 extension 编译 / 加载失败。
        """
        if self._module is not None:
            return self._module
        with self._lock:
            if self._module is not None:
                return self._module
            if not torch.cuda.is_available():
                raise RuntimeError(f"{self.owner} requires a CUDA device")

            major, minor = torch.cuda.get_device_capability()
            if self._min_capability is not None and (major, minor) < self._min_capability:
                raise RuntimeError(f"{self.owner} {self._capability_reason}; current device is sm_{major}{minor}")
            include_dirs = self._include_dirs() if callable(self._include_dirs) else self._include_dirs

            from torch.utils.cpp_extension import load

            arch = f"{major}{minor}"
            kwargs: dict[str, Any] = {}
            if include_dirs:
                kwargs["extra_include_paths"] = [str(path) for path in include_dirs]
            self._module = load(
                name=self.name,
                sources=[str(path) for path in self._sources],
                extra_cflags=["-O3", f"-std={self._cxx_std}"],
                extra_cuda_cflags=[
                    "-O3",
                    f"-std={self._cxx_std}",
                    f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    *self._extra_cuda_cflags,
                ],
                verbose=verbose,
                **kwargs,
            )
            return self._module
