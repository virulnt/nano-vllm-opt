"""FlashInfer attention 的 host 规划与持久 CUDA graph 缓冲。

所有 attention 调用（原精度 KV 的 prefill / decode、FP8 KV 的新鲜与分页 prefill、可选的 FP8 decode、
MTP 验证步）都在 host prepare 阶段 ``plan()`` 一次，本步所有层共享同一份规划；attention 层只 ``run()``。
"""

from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import torch


@dataclass
class FlashInferPlan:
    """一次 attention 调用的规划结果；所有层共享，graph manager 持有捕获计划。"""

    wrapper: object
    token_head_scales: bool = False
    # 规划时写进 FlashInfer 的 softmax 缩放；执行时与 attention 层的 scale 核对，不一致显式报错。
    sm_scale: float | None = None

    def run(self, q, k, v, k_scales=None, v_scales=None):
        """执行已在 capture 外规划的 attention，不读取 host 元数据。"""
        if k.ndim == 3:
            return self.wrapper.run(q, k, v)
        kwargs = {"kv_cache_sf": (k_scales, v_scales)} if self.token_head_scales else {}
        return self.wrapper.run(q, (k, v), **kwargs)


def _host_int32(values) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.int32))


class _GatherIndexStaging:
    """device 页表展开用的 pinned gather 下标，两槽轮换。

    H2D 用 ``non_blocking``：同一槽在上一次拷贝完成前不能覆写，复用前等它的 event。容量按需翻倍；
    换缓冲前已等过该槽 event，旧缓冲不再被拷贝引用。
    """

    def __init__(self, slots: int = 2):
        self._buffers: list[torch.Tensor | None] = [None] * slots
        self._events: list[torch.cuda.Event | None] = [None] * slots
        self._next = 0

    def acquire(self, total: int) -> tuple[torch.Tensor, int]:
        slot = self._next
        self._next = (slot + 1) % len(self._buffers)
        if self._events[slot] is not None:
            self._events[slot].synchronize()
        buffer = self._buffers[slot]
        if buffer is None or buffer.numel() < total:
            capacity = max(total, 2 * buffer.numel() if buffer is not None else 4096)
            self._buffers[slot] = buffer = torch.empty(capacity, dtype=torch.int32, device="cpu", pin_memory=True)
        return buffer[:total], slot

    def record(self, slot: int) -> None:
        if self._events[slot] is None:
            self._events[slot] = torch.cuda.Event()
        self._events[slot].record()


def _page_indices(block_tables, counts: np.ndarray, staging: _GatherIndexStaging | None = None):
    """把各行前 ``counts[i]`` 个物理页号压平成 FlashInfer 的 ``paged_kv_indices``。

    Args:
        block_tables: host 上的逐行页号列表，或 device 上 ``(rows, max_blocks)`` int32 的补齐页表。
        counts: ``(rows,)`` 每行可见页数（host）。
        staging: device 页表路径的 pinned 索引缓冲；None 时用可分页内存（H2D 同步，仅供测试）。

    device 页表：host 只按 ``counts`` 算出展平后的 gather 下标（不读页号本身），一次 H2D 后在 GPU 上
    ``index_select``，不触发 host 同步。越界与负页号无法在 host 检查，由调用方保证页表覆盖可见 KV
    （runner 的 persistent 页表只写已分配页）。
    """
    if isinstance(block_tables, torch.Tensor):
        rows, width = block_tables.shape
        if len(counts) != rows or (rows and int(counts.max()) > width):
            raise ValueError("FlashInfer device block table 的行数或宽度不能覆盖可见 KV")
        if not block_tables.is_contiguous():
            raise ValueError("FlashInfer device block table 必须行连续，才能按展平下标 gather")
        counts = np.asarray(counts, dtype=np.int64)
        total = int(counts.sum())
        # 第 j 个输出属于第 r 行时，展平下标 = r * width + (j - starts[r])。
        offsets = np.arange(rows, dtype=np.int64) * width - (np.cumsum(counts) - counts)
        flat = np.arange(total, dtype=np.int64) + np.repeat(offsets, counts)
        if staging is None:
            index = torch.from_numpy(flat.astype(np.int32)).to(block_tables.device)
        else:
            host, slot = staging.acquire(total)
            host.numpy()[:] = flat
            index = host.to(block_tables.device, non_blocking=True)
            staging.record(slot)
        return block_tables.view(-1).index_select(0, index)
    if len(block_tables) != len(counts):
        raise ValueError("FlashInfer block table 行数与 key_lengths 不一致")
    parts = []
    for table, count in zip(block_tables, counts.tolist(), strict=True):
        part = np.asarray(table[:count], dtype=np.int32)
        if part.size != count or (count and part.min() < 0):
            raise ValueError("FlashInfer block table 不能覆盖可见 KV，或包含负页号")
        parts.append(part)
    return torch.from_numpy(np.concatenate(parts) if parts else np.empty(0, dtype=np.int32))


# 4B 几何下 fa2 prefill / decode 的规划在 256 行、8192 token 内实测不超过 16 KiB；1 MiB 留足余量。
_INT_WORKSPACE_BYTES = 1 << 20
# graph bucket（decode 至多 512 行）共用的一份按 FlashInfer 默认大小分配。
_GRAPH_INT_WORKSPACE_BYTES = 8 << 20


class FlashInferRuntime:
    """每个 runner 一份工作区；每个 (模式, graph bucket, plan_key) 一个 wrapper。

    graph bucket 的 wrapper 持有固定地址的分页索引缓冲，CUDA graph 捕获其 ``run()``；每次 replay 前
    在 capture 外重新 ``plan()``，把本批索引写进同一组缓冲。decode 的 split 拓扑由 FlashInfer 固定。

    int workspace（FlashInfer 的规划信息）不用 wrapper 自带的 8 MiB：graph bucket 与混合批的分组 wrapper
    多在 KV 分配之后才创建，按个数累计会超出显存预算。所有 graph bucket 共用一份（任一 bucket 都在
    replay 前于同一 stream 上重新规划，同一时刻只有一个规划在用）；非 graph wrapper 各持一份
    ``_INT_WORKSPACE_BYTES``，因为同一步的多个分组需要同时有效的规划。规划超出容量时 FlashInfer 的
    ``aligned_alloc`` 显式报错。
    """

    def __init__(self, num_heads, num_kv_heads, head_dim, dtype, kv_dtype, block_size, max_model_len):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.kv_dtype = kv_dtype
        self.block_size = block_size
        self.max_pages = -(-max_model_len // block_size)
        self._wrappers = {}
        self._gather_staging = _GatherIndexStaging()
        # 第一次使用前必须清零；在 warmup 前分配，显存规划才能观察到这份常驻成本。
        # 常驻缓冲（float workspace 与各 wrapper 自带的 int workspace）先清空缓存再一起分配，独占新段：
        # 若落进加载 / warmup 留下的临时大段，该段在 warmup 后无法归还，规划器会把段内空洞计为已用，
        # 4B / 4070 上实测 KV 块因此少约 17%。
        torch.cuda.empty_cache()
        with torch.inference_mode(False):
            self.workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
            self._graph_int_workspace = torch.empty(_GRAPH_INT_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
            for mode in ("ragged", "paged", "decode"):
                self._wrapper(mode, None, None, 0)
        # wrapper 构造时自带的 8 MiB int workspace 已被替换释放，归还缓存，不让规划器把它计为已用。
        torch.cuda.empty_cache()

    def prepare(self, query_lengths, key_lengths, block_tables=None, *, decode=False, graph_batch=None, plan_key=None):
        """在 host 上规划一步；禁止在 CUDA graph capture 内发起规划。

        Args:
            query_lengths/key_lengths: 各行的新 query / 可见 KV token 数，均为 host 整数。
            block_tables: 各行的物理页号（host 列表或 device 补齐页表）；None 表示新鲜 ragged prefill。
            decode: 每行恰好一个 query，使用 decode wrapper。
            graph_batch: 固定 bucket 的行数；给出时复用该 bucket 的持久 GPU 索引。paged prefill 的 graph
                bucket 还要求 query 总行数不超过捕获时的值（MTP 验证每个宽度桶内的 query 数固定）。
            plan_key: 区分共用同一 bucket 行数、但 graph 不同的调用方（如 MTP 验证 graph）。
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FlashInfer plan() 必须在 CUDA graph capture 外调用")
        # 首次 prepare 可能发生在 inference_mode 内（graph capture、warmup），之后的普通 step 在其外重规划，
        # 而 plan() 会原地写 wrapper 的持久索引与内部缓冲：这些 tensor 必须是普通 tensor，否则 PyTorch 拒绝
        # 在 inference_mode 外原地更新 inference tensor。
        with torch.inference_mode(False):
            return self._prepare(query_lengths, key_lengths, block_tables, decode=decode,
                                 graph_batch=graph_batch, plan_key=plan_key)

    def prepare_verify_rows(self, query_lengths, key_lengths, block_tables, *, graph_batch=None, plan_key=None):
        """每个验证位置只看到截至自身的 KV，且与普通 decode 使用同一种 attention 规划。"""
        lengths = [position for count, end in zip(query_lengths, key_lengths, strict=True)
                   for position in range(end - count + 1, end + 1)]
        if graph_batch is None:
            tables = [table for table, count in zip(block_tables, query_lengths, strict=True) for _ in range(count)]
        else:
            # 同一验证 graph 内的请求宽度相同；页表按同样的请求顺序展开。
            tables = block_tables.repeat_interleave(query_lengths[0], dim=0)
        return self.prepare([1] * len(lengths), lengths, tables, decode=True,
                            graph_batch=len(lengths) if graph_batch is not None else None, plan_key=plan_key)

    def _wrapper(self, mode, graph_batch, plan_key, total_rows):
        import flashinfer

        key = (mode, graph_batch, plan_key)
        entry = self._wrappers.get(key)
        if entry is not None:
            return entry
        graph = {}
        if graph_batch is not None:
            graph = {
                "use_cuda_graph": True,
                "paged_kv_indptr_buffer" if mode == "decode" else "paged_kv_indptr_buf":
                    torch.empty(graph_batch + 1, dtype=torch.int32, device="cuda"),
                "paged_kv_indices_buffer" if mode == "decode" else "paged_kv_indices_buf":
                    torch.empty(graph_batch * self.max_pages, dtype=torch.int32, device="cuda"),
                "paged_kv_last_page_len_buffer" if mode == "decode" else "paged_kv_last_page_len_buf":
                    torch.empty(graph_batch, dtype=torch.int32, device="cuda"),
            }
        if mode == "ragged":
            if graph:
                raise ValueError("新鲜 ragged prefill 不走 CUDA graph")
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(self.workspace, kv_layout="NHD", backend="fa2")
        elif mode == "paged":
            if graph:
                graph["qo_indptr_buf"] = torch.empty(graph_batch + 1, dtype=torch.int32, device="cuda")
                graph["max_total_num_rows"] = total_rows
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, kv_layout="NHD", backend="fa2", **graph
            )
        else:
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace, kv_layout="NHD", backend="fa2", use_tensor_cores=True, **graph
            )
        int_workspace = (self._graph_int_workspace if graph
                         else torch.empty(_INT_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"))
        wrapper.reset_workspace_buffer(self.workspace, int_workspace)
        entry = (wrapper, torch.cuda.Event())
        self._wrappers[key] = entry
        return entry

    def _prepare(self, query_lengths, key_lengths, block_tables, *, decode, graph_batch, plan_key):
        mode = "decode" if decode else "ragged" if block_tables is None else "paged"
        wrapper, uploaded = self._wrapper(mode, graph_batch, plan_key, sum(query_lengths))
        cu_q = _host_int32([0, *accumulate(query_lengths)])
        common = {"q_data_type": self.dtype, "kv_data_type": self.kv_dtype, "sm_scale": self.head_dim**-0.5}
        token_head_scales = self.kv_dtype == torch.float8_e4m3fn and mode != "ragged"
        if mode == "ragged":
            # 新鲜 prefill 读本步原精度 K/V，即使缓存 payload 是 FP8。
            common["kv_data_type"] = self.dtype
            args = (cu_q, _host_int32([0, *accumulate(key_lengths)]), self.num_heads, self.num_kv_heads, self.head_dim)
        else:
            lengths = np.asarray(key_lengths, dtype=np.int64)
            counts = -(-lengths // self.block_size)
            args = (_host_int32(np.concatenate(([0], np.cumsum(counts)))), _page_indices(block_tables, counts, self._gather_staging),
                    _host_int32(np.where(lengths > 0, (lengths - 1) % self.block_size + 1, 0)),
                    self.num_heads, self.num_kv_heads, self.head_dim, self.block_size)
            common["use_token_head_sf"] = token_head_scales
            if not decode:
                args = (cu_q, *args)
        if not decode:
            common["causal"] = True

        # FlashInfer 在 CPU 上覆写同一个 wrapper 的 pinned workspace，再异步上传。
        # 只等上次规划的 H2D，不等该规划之后提交的 attention；首次调用时 event 尚未记录，无需等待。
        uploaded.synchronize()
        try:
            wrapper.plan(*args, **common)
        finally:
            # 即使规划异常退出，也保护可能已提交的拷贝。
            uploaded.record()
        return FlashInferPlan(wrapper, token_head_scales, common["sm_scale"])


def run_fresh(q, k, v, metadata, softmax_scale):
    """新鲜 prefill 必须消费原精度 K/V，即使缓存 payload 为 FP8。"""
    return _require_plan(metadata, softmax_scale).run(q, k, v)


def run_paged(q, storage, metadata, softmax_scale):
    """直接读取 NHD payload 与 token-head FP32 scale 页，不物化反量化缓存。"""
    return _require_plan(metadata, softmax_scale).run(q, storage.k_cache, storage.v_cache,
                                                      storage.k_scale_cache, storage.v_scale_cache)


def _require_plan(metadata, softmax_scale):
    plan = getattr(metadata, "attention_plan", None)
    if plan is None:
        raise RuntimeError("FlashInfer attention 缺少 host 规划；需由 runner 在 forward/capture 外调用 prepare()")
    # 规划按 head_dim**-0.5 写入缩放（当前所有模型如此）；层若用别的缩放，plan 会静默算错，必须拒绝。
    if softmax_scale is not None and plan.sm_scale is not None and abs(softmax_scale - plan.sm_scale) > 1e-6 * plan.sm_scale:
        raise ValueError(f"attention 层 softmax_scale={softmax_scale} 与 FlashInfer 规划的 {plan.sm_scale} 不一致")
    return plan
