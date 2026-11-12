"""FlashInfer GDN 预填充与块起点检查点导出。

    活动池与检查点池每头均为 [V,K]，K 连续。

接口对应 FlashInfer 0.7.3 的 gdn_prefill.py。
log gate 用自然对数；每序列 floor(length/64) 个 checkpoint，索引导出仅支持非 CP 路径。
"""

from collections.abc import Sequence
from itertools import accumulate

import torch

__all__ = [
    "build_export_slot",
    "build_flashinfer_export_plan",
    "build_host_export_slots",
    "chunk_gated_delta_rule_flashinfer",
]


def build_host_export_slots(num_chunks: int, exports: Sequence[tuple[int, int]], num_rows: int) -> tuple[int, ...]:
    """生成长度为 sum(ceil(length/64)) 的 host 映射，未导出的块标为 -1。

    exports 中的块号和目标行号必须分别唯一，且落在 [0,num_chunks)、[0,num_rows) 内。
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
    return tuple(slot_of_chunk)


def build_export_slot(num_chunks: int, exports: Sequence[tuple[int, int]], num_rows: int,
                      device: torch.device) -> torch.Tensor:
    slot_of_chunk = build_host_export_slots(num_chunks, exports, num_rows)
    # 用 pinned 缓冲支持异步 H2D，避免 pageable 拷贝阻塞 host 提交后续 kernel。
    return torch.tensor(slot_of_chunk, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


def build_flashinfer_export_plan(query_lengths, pairs, device):
    """在 runner 已知 host 映射时构造一次计划，所有层复用，异步 H2D 不等待本流。"""
    offsets = list(accumulate(((length + 63) // 64 for length in query_lengths), initial=0))
    selected = {block: row for row, (block, _) in enumerate(pairs)}
    boundary_indices = []
    for length, offset in zip(query_lengths, offsets[:-1], strict=True):
        boundary_indices.extend(
            selected.get(offset + c, -1) if c < (length + 63) // 64 else -1 for c in range(1, length // 64 + 1)
        )

    def to_device(values, dtype):
        return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)

    # BF16 工作区按导出顺序紧凑排布，FP32 检查点池可直接用物理槽号。
    indices = to_device(
        [boundary_indices, [pairs[row][1] if row >= 0 else -1 for row in boundary_indices]], torch.int32
    )
    return {
        "rows": to_device([slot for _, slot in pairs], torch.int64),
        "checkpoint_cu_starts": to_device(
            list(accumulate((length // 64 for length in query_lengths), initial=0)), torch.int32
        ),
        "checkpoint_state_indices": indices[0],
        "checkpoint_pool_indices": indices[1],
        "initial_rows": [
            (row, n) for n, offset in enumerate(offsets[:-1]) for row, (block, _) in enumerate(pairs) if block == offset
        ],
    }


def _workspace_tensor(workspace, name, shape, dtype, device):
    if workspace is None:
        return torch.empty(shape, dtype=dtype, device=device)
    tensor = workspace.get(name)
    needed = 1
    for extent in shape:
        needed *= extent
    if tensor is None or tensor.numel() < needed or tensor.dtype != dtype or tensor.device != device:
        tensor = torch.empty(needed, dtype=dtype, device=device)
        workspace[name] = tensor
    return tensor[:needed].view(shape)


def _can_update_pool_in_place(use_cp, query_lengths, heads, device):
    # SM120 CP 的首块 CTA 读取初态，末块 CTA 写终态，两者没有 grid 级同步。
    # 一个 CP 块至少含 64 token。可能跨块时，使用上游的 host 判据避免初末态别名。
    longest = max(query_lengths, default=0)
    if use_cp is False or longest <= 64:
        return True
    if use_cp is True:
        return False
    from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import should_use_cp_host
    from flashinfer.utils import get_compute_capability, get_device_name, get_device_sm_count

    capability = get_compute_capability(device)
    parallel_work = len(query_lengths) * heads
    if capability != (12, 0):
        return False
    return not should_use_cp_host(
        parallel_work, get_device_sm_count(device), get_device_name(device), device_capability=capability
    )


def chunk_gated_delta_rule_flashinfer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    export_slot: torch.Tensor | None = None,
    export_states: torch.Tensor | None = None,
    *,
    use_qk_l2norm_in_kernel: bool = True,
    query_lengths: Sequence[int] | None = None,
    export_rows: torch.Tensor | None = None,
    export_plan: dict | None = None,
    workspace: dict | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    beta_is_logit: bool = False,
    state_pool: torch.Tensor | None = None,
    state_pool_rows: torch.Tensor | None = None,
    use_cp: bool | str = "auto",
    return_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """运行 packed 预填充并把所选块起点状态写入检查点池。

    Args:
        q, k, v: BF16 ``(1, T, H/HV, D)``；支持 HV/H 为整数的原生 GVA。
        g, beta: ``(1, T, HV)``，自然对数衰减与 sigmoid 后的更新门。
        initial_state: FP32 ``(N, HV, V, K)``，None 表示零初态。
        cu_seqlens: CUDA int32/int64 ``(N + 1,)`` packed 序列偏移。
        export_slot: int32 ``(sum(ceil(length / 64)),)``，全局块号到池行，-1 跳过。
        export_states: 连续 ``(R, HV, V, K)`` FP32/BF16 池；只写选中行。
        use_qk_l2norm_in_kernel: FP32 L2 归一化、eps=1e-6 后舍入到输入 dtype（FlashInfer normalize_qk）。
        query_lengths: 必填的 host 序列长度，避免读取 device cu_seqlens 引入同步。
        export_rows: 选中池行，必须唯一且与 export_slot 的非负值相同。引擎传已有 metadata.slots，
            避免动态 nonzero 的 host 同步；独立调用省略时允许为构造这些行同步一次。
        export_plan: runner 用 host pairs 预建的检查点映射；跨层复用且无需层内 H2D。
        workspace: 当前 CUDA stream 上串行使用的缓冲字典，可由多层共享；返回张量会被下次调用覆盖。
        A_log, dt_bias: 同时传入时 g 视为原始 gate logits；仅用于 FlashInfer 原生 gate 接口对照。
        beta_is_logit: beta 是否为原始 logits；保持输入 dtype 决定的 sigmoid 舍入。
        state_pool, state_pool_rows: 可选活动池 [capacity, HV, V, K] 与 int64 行索引。
            行号必须有效且互异，此时 initial_state 必须为 None。
        return_final_state: 是否额外返回按 batch 排列的 FP32 末态。只消费池时可设为 False，
            此时 FP32 活动池可由 FlashInfer 按行号原地更新。
        use_cp: 无导出时，``"auto"`` 用 FlashInfer 按序列/head 并行度与 SM 数选 chunk 并行，
            False 强制关闭；索引导出只支持非 CP，导出时显式传 True 报错。

    Returns:
        输出 ``(1, T, HV, V)`` BF16 与末态 ``(N, HV, V, K)`` FP32，省略末态时返回 None。

    Raises:
        ValueError: 输入或导出池契约不满足。
        ImportError: 未安装支持此接口的 FlashInfer。
    """
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape:
        raise ValueError("FlashInfer packed q/k 要求相同的 (1, T, HV, K) 形状")
    if v.shape[:2] != q.shape[:2] or v.shape[2] % q.shape[2] or q.shape[-1] != v.shape[-1]:
        raise ValueError("FlashInfer GDN 要求 HV/H 是整数且 K=V")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("FlashInfer GDN P1 只支持 BF16 q/k/v")
    if (export_slot is None) != (export_states is None):
        raise ValueError("export_slot 与 export_states 必须同时给出")
    n, heads, dk, dv = len(cu_seqlens) - 1, v.shape[2], k.shape[-1], v.shape[-1]
    if initial_state is not None and (
        initial_state.dtype != torch.float32 or initial_state.shape != (n, heads, dv, dk)
    ):
        raise ValueError("initial_state 必须为 (N, HV, V, K) FP32")
    if query_lengths is None:
        raise ValueError("FlashInfer prefill 需要 host query_lengths，不能隐式读取 device cu_seqlens")
    if len(query_lengths) != n or sum(query_lengths) != q.shape[1]:
        raise ValueError("query_lengths 必须与 packed 输入一致")
    if use_cp not in ("auto", True, False):
        raise ValueError(f"use_cp 必须是 'auto'、True 或 False，实际 {use_cp!r}")
    if use_cp is True and export_slot is not None:
        raise ValueError("FlashInfer 索引检查点导出只支持非 CP 路径，不能强制 use_cp=True")
    state_shape = (n, heads, dv, dk)
    indexed_state = False
    kwargs = {}
    fi_state = None
    # 同一底层池可以同时接收中间检查点和末态；这种情况沿用先导出、再提交活动槽的写回顺序。
    shared_pool = (
        state_pool is not None and export_states is not None
        and state_pool.untyped_storage().data_ptr() == export_states.untyped_storage().data_ptr()
    )
    if state_pool is not None:
        if initial_state is not None or state_pool_rows is None:
            raise ValueError("直接池读写需要 state_pool_rows，且不能同时传 initial_state")
        from .prefill import checkpoint_gather_flashinfer, validate_state_pool

        # FI 的索引写回会返回整个池。显式索取 FP32 末态或导出块零的调用需要按 batch 排列的状态。
        indexed_state = (
            state_pool.dtype == torch.float32 and not return_final_state and not shared_pool
            and (export_slot is None or (export_plan is not None and not export_plan["initial_rows"]))
            and (export_slot is not None or _can_update_pool_in_place(use_cp, query_lengths, heads, q.device))
        )
        if indexed_state:
            validate_state_pool(state_pool, state_pool_rows, state_shape, q.device)
            fi_state = state_pool
            kwargs["state_indices"] = state_pool_rows
        else:
            fi_state = _workspace_tensor(workspace, "initial_state", state_shape, torch.float32, q.device)
            checkpoint_gather_flashinfer(state_pool, state_pool_rows, fi_state)
    elif state_pool_rows is not None:
        raise ValueError("state_pool_rows 必须与 state_pool 一起传入")
    elif initial_state is not None:
        fi_state = initial_state.to(q.device).contiguous()
    checkpoints = rows = None
    direct_export = False
    if export_slot is not None:
        counts = [(length + 63) // 64 for length in query_lengths]
        offsets = list(accumulate(counts, initial=0))
        if export_slot.shape != (offsets[-1],) or export_slot.dtype != torch.int32:
            raise ValueError("export_slot 必须为全局块数长度的 int32 向量")
        if (
            export_states.device != q.device or export_states.dtype not in (torch.float32, torch.bfloat16)
            or not export_states.is_contiguous()
        ):
            raise ValueError("导出池必须为连续 FP32/BF16")
        if export_states.shape[1:] != (heads, dv, dk):
            raise ValueError("导出池必须为 (R, HV, V, K)")
        if export_plan is not None:
            rows = export_plan["rows"]
            direct_export = (
                export_states.dtype == torch.float32 and not shared_pool
                and not export_plan["initial_rows"] and "checkpoint_pool_indices" in export_plan
                and (initial_state is None or fi_state.untyped_storage().data_ptr() != export_states.untyped_storage().data_ptr())
            )
            checkpoints = export_states if direct_export else _workspace_tensor(
                workspace, "checkpoints", (len(rows), heads, dv, dk), torch.float32, q.device
            )
            # 生产导出点 c>=1，无需复制初态填充随后会被覆盖的 M 份矩阵。
            for row, seq in export_plan["initial_rows"]:
                if fi_state is None:
                    checkpoints[row].zero_()
                else:
                    checkpoints[row].copy_(fi_state[seq])
            index_key = "checkpoint_pool_indices" if direct_export else "checkpoint_state_indices"
            kwargs.update(
                checkpoint_cu_starts=export_plan["checkpoint_cu_starts"],
                checkpoint_state_indices=export_plan[index_key],
            )
        else:
            if export_rows is None:
                export_rows = export_slot[export_slot >= 0].long()
            rows = export_rows.long().sort().values
            # 非热路径兼容入口；生产由 runner 提供 export_plan，不执行排序或同步的 H2D。
            sorted_slots, sorted_blocks = export_slot.sort()
            selected_blocks = sorted_blocks[torch.searchsorted(sorted_slots, rows.to(export_slot.dtype))]
            seq_ids = torch.bucketize(selected_blocks, torch.tensor(offsets[1:], device=q.device), right=True)
            if fi_state is None:
                checkpoints = torch.zeros((len(rows), heads, dv, dk), dtype=torch.float32, device=q.device)
            else:
                checkpoints = fi_state.index_select(0, seq_ids)
            checkpoint_starts = list(accumulate((length // 64 for length in query_lengths), initial=0))
            boundary_blocks = []
            for length, offset in zip(query_lengths, offsets[:-1], strict=True):
                boundary_blocks.extend(
                    offset + c if c < (length + 63) // 64 else -1 for c in range(1, length // 64 + 1)
                )
            block_ids = torch.tensor(boundary_blocks, device=q.device, dtype=torch.long)
            pool_rows = export_slot.index_select(0, block_ids.clamp_min(0))
            scratch_rows = torch.searchsorted(rows, pool_rows.long()).to(torch.int32)
            scratch_rows = torch.where((block_ids >= 0) & (pool_rows >= 0), scratch_rows, -1)
            kwargs.update(
                checkpoint_cu_starts=torch.tensor(checkpoint_starts, dtype=torch.int32, device=q.device),
                checkpoint_state_indices=scratch_rows,
            )
        kwargs.update(state_checkpoints=checkpoints, checkpoint_every_n_tokens=64)
    final = state_pool if indexed_state else _workspace_tensor(
        workspace, "final_state", state_shape, torch.float32, q.device,
    )
    if initial_state is not None and fi_state.untyped_storage().data_ptr() == final.untyped_storage().data_ptr():
        # 上一步借出的 workspace 末态可作为本步输入；读取前先脱离将被覆盖的输出缓冲。
        saved = _workspace_tensor(workspace, "initial_state", state_shape, torch.float32, q.device)
        saved.copy_(fi_state)
        fi_state = saved
    output_buffer = _workspace_tensor(workspace, "output", tuple(v.shape[1:]), v.dtype, q.device)
    host_cu = None if query_lengths is None else list(accumulate(query_lengths, initial=0))
    output, final = chunk_gated_delta_rule(
        q.squeeze(0).contiguous(),
        k.squeeze(0).contiguous(),
        v.squeeze(0).contiguous(),
        g=g.squeeze(0).float().contiguous(),
        beta=(beta.squeeze(0) if beta_is_logit else beta.squeeze(0).float()).contiguous(),
        use_gate_in_kernel=A_log is not None,
        A_log=A_log,
        dt_bias=dt_bias,
        beta_is_logit=beta_is_logit,
        output=output_buffer,
        initial_state=fi_state,
        output_final_state=True,
        output_state=final,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        gate_domain="log",
        use_cp=False if checkpoints is not None else use_cp,
        backend="flashinfer",
        cu_seqlens_cpu=host_cu,
        **kwargs,
    )
    if checkpoints is not None and not direct_export:
        from .prefill import checkpoint_scatter_flashinfer

        checkpoint_scatter_flashinfer(checkpoints, export_states, rows)
    if state_pool is not None and not indexed_state:
        from .prefill import checkpoint_scatter_flashinfer

        checkpoint_scatter_flashinfer(final, state_pool, state_pool_rows)
    return output.unsqueeze(0), final if return_final_state else None
