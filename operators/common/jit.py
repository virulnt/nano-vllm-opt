"""按当前设备架构惰性编译并复用 CUDA extension；CUDA、架构或头文件不满足时直接报错。"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

__all__ = ["LazyCudaExtension"]


class LazyCudaExtension:
    """首次 load 编译/读磁盘缓存，之后复用同一模块；锁避免并发首次编译。

    Args:
        name: extension 模块名，同时是 torch 构建缓存目录名。
        owner: 报错信息里的算子族名，如 ``"operators.kv.cuda"``。
        sources: ``.cu`` / ``.cpp`` 源文件。
        include_dirs: 额外 include 路径。
        extra_cuda_cflags: 追加在 ``-O3 -std=... -gencode=...`` 之后的 nvcc flag。
    """

    def __init__(
        self,
        *,
        name: str,
        owner: str,
        sources: Sequence[Path],
        include_dirs: Sequence[Path] = (),
        extra_cuda_cflags: Sequence[str] = (),
    ) -> None:
        self.name = name
        self.owner = owner
        self._sources = tuple(sources)
        self._include_dirs = include_dirs
        self._extra_cuda_cflags = tuple(extra_cuda_cflags)
        self._lock = threading.Lock()
        self._module: Any = None

    def load(self, verbose: bool = False) -> Any:
        """编译或复用 extension 并返回模块。

        Raises:
            RuntimeError: 没有 CUDA 设备，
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

            from torch.utils.cpp_extension import load

            arch = f"{major}{minor}"
            self._module = load(
                name=self.name,
                sources=[str(path) for path in self._sources],
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++17",
                    f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    *self._extra_cuda_cflags,
                ],
                verbose=verbose,
                extra_include_paths=[str(path) for path in self._include_dirs],
            )
            return self._module
