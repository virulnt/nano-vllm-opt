"""GDN 前向中途导出的 host 侧元数据：全局块号到检查点池行的映射表。"""

from __future__ import annotations

from collections.abc import Sequence

import torch

__all__ = ["build_export_slot"]


def build_export_slot(
    num_chunks: int,
    exports: Sequence[tuple[int, int]],
    num_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """把 host 端「全局块号 → 目标行」编成设备映射表 ``(NT,)`` int32，-1 表示不导出。

    Args:
        num_chunks: 本批全部序列的块数之和，即 ``sum(ceil(len_n / 64))``。
        exports: ``(全局块号, 目标行)`` 对；块号互不相同，行号互不相同。
        num_rows: 目标张量的行数，行号必须落在 ``[0, num_rows)``。
        device: 映射表所在设备。

    Raises:
        ValueError: 块号或行号越界 / 重复。
    """
    slot_of_chunk = [-1] * num_chunks
    rows = set()
    for chunk, row in exports:
        if not 0 <= chunk < num_chunks:
            raise ValueError(f"导出块号 {chunk} 越界，本批共 {num_chunks} 块")
        if slot_of_chunk[chunk] != -1:
            raise ValueError(f"导出块号 {chunk} 重复")
        if not 0 <= row < num_rows or row in rows:
            raise ValueError(f"导出目标行 {row} 越界或重复（共 {num_rows} 行）")
        slot_of_chunk[chunk] = row
        rows.add(row)
    # 用 pinned 缓冲支持异步 H2D，避免 pageable 拷贝阻塞 host 提交后续 kernel。
    return torch.tensor(slot_of_chunk, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)
