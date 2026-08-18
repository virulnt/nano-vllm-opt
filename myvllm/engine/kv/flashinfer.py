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


def _page_indices(block_tables, counts: np.ndarray):
    """把各行前 ``counts[i]`` 个物理页号压平成 FlashInfer 的 ``paged_kv_indices``。

    Args:
        block_tables: host 上的逐行页号列表，或 device 上 ``(rows, max_blocks)`` int32 的补齐页表。
        counts: ``(rows,)`` 每行可见页数（host）。

    device 页表在 GPU 上按 ``output_size`` 展开，不触发 host 同步；越界与负页号无法在 host 检查，
    由调用方保证页表覆盖可见 KV（runner 的 persistent 页表只写已分配页）。
    """
    if isinstance(block_tables, torch.Tensor):
        rows, width = block_tables.shape
        if len(counts) != rows or (rows and int(counts.max()) > width):
            raise ValueError("FlashInfer device block table 的行数或宽度不能覆盖可见 KV")
        total = int(counts.sum())
        device = block_tables.device
        counts_dev = torch.as_tensor(counts, dtype=torch.int64).to(device, non_blocking=True)
        row = torch.repeat_interleave(torch.arange(rows, device=device), counts_dev, output_size=total)
        starts = torch.as_tensor(np.concatenate(([0], np.cumsum(counts)[:-1])), dtype=torch.int64)
        col = torch.arange(total, device=device) - starts.to(device, non_blocking=True)[row]
        return block_tables[row, col].to(torch.int32)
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
    在 capture 外重新 ``plan()``，把本批索引写进同一组缓冲。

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
                bucket 还要求 query 总行数不超过捕获时的值（MTP 验证每行固定 1+k）。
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

    def _wrapper(self, mode, graph_batch, plan_key, total_rows):
        import flashinfer

        key = (mode, graph_batch, plan_key)
        wrapper = self._wrappers.get(key)
        if wrapper is not None:
            return wrapper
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
        self._wrappers[key] = wrapper
        return wrapper

    def _prepare(self, query_lengths, key_lengths, block_tables, *, decode, graph_batch, plan_key):
        mode = "decode" if decode else "ragged" if block_tables is None else "paged"
        wrapper = self._wrapper(mode, graph_batch, plan_key, sum(query_lengths))
        cu_q = _host_int32([0, *accumulate(query_lengths)])
        common = {"q_data_type": self.dtype, "kv_data_type": self.kv_dtype, "sm_scale": self.head_dim**-0.5}
        token_head_scales = self.kv_dtype == torch.float8_e4m3fn and mode != "ragged"
        if mode == "ragged":
            # 新鲜 prefill 读本步原精度 K/V，即使缓存 payload 是 FP8。
            common["kv_data_type"] = self.dtype
            wrapper.plan(cu_q, _host_int32([0, *accumulate(key_lengths)]), self.num_heads, self.num_kv_heads,
                         self.head_dim, causal=True, **common)
        else:
            lengths = np.asarray(key_lengths, dtype=np.int64)
            counts = -(-lengths // self.block_size)
            args = (_host_int32(np.concatenate(([0], np.cumsum(counts)))), _page_indices(block_tables, counts),
                    _host_int32(np.where(lengths > 0, (lengths - 1) % self.block_size + 1, 0)),
                    self.num_heads, self.num_kv_heads, self.head_dim, self.block_size)
            common["use_token_head_sf"] = token_head_scales
            if decode:
                # 固定 split 拓扑由 FlashInfer graph-aware planner 保证；每次 replay 前重新规划。
                wrapper.plan(*args, **common)
            else:
                wrapper.plan(cu_q, *args, causal=True, **common)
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
