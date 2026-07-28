"""在严重 KV pressure 下按全局 V/K importance 回收 active page。"""

from dataclasses import dataclass

import torch

from myvllm.engine.kv.block_manager import BlockManager
from myvllm.engine.sequence import Sequence


@dataclass
class EvictionStats:
    """KV pressure / preemption / swap 累计统计。"""

    evicted_blocks: int = 0
    freed_blocks: int = 0
    critical_entries: int = 0
    critical_steps: int = 0
    lossy_reclaim_attempts: int = 0
    lossy_reclaim_successes: int = 0
    preemptions: int = 0
    recomputed_prefill_tokens: int = 0
    preemptions_avoided: int = 0
    max_kv_utilization: float = 0.0
    swap_preemptions: int = 0
    swap_out_bytes: int = 0
    swap_out_pending_ms: float = 0.0
    swap_in_bytes: int = 0
    swap_restore_ready_ms: float = 0.0
    swap_event_wait_ms: float = 0.0
    swap_overflow_recompute: int = 0
    swap_overflow_lease: int = 0
    swap_overflow_pages: int = 0
    swap_release_waits: int = 0
    # 抢占水位：低水位提前发起的换出、因高水位推迟的准入/换回、同一请求被再次抢占的次数。
    # headroom_deferrals 按调度步计：同一请求被连续推迟 N 步记 N 次，反映被挡的步数而非请求数。
    proactive_swap_preemptions: int = 0
    headroom_deferrals: int = 0
    repeat_preemptions: int = 0
    # repeat_preemptions 的子集：自上次抢占以来未产出新 token 就再次被抢占（恢复被白做）。
    repeat_preemptions_no_progress: int = 0
    swapped_requests_peak: int = 0
    swap_restore_reused_blocks: int = 0
    swap_restore_h2d_blocks: int = 0
    swap_failures: int = 0


class PagedEvictionRunner:
    """从 active sequences 中回收 importance 最低的独占封闭页。"""

    def __init__(
        self,
        block_manager: BlockManager,
        block_size: int,
        min_retained_tokens: int,
        recent_window: int,
        score_provider,
        stats: EvictionStats | None = None,
    ):
        assert min_retained_tokens >= block_size
        assert min_retained_tokens % block_size == 0
        assert recent_window >= 0

        self.block_manager = block_manager
        self.block_size = block_size
        self.min_retained_tokens = min_retained_tokens
        self.recent_window = recent_window
        self.score_provider = score_provider
        self.stats = stats if stats is not None else EvictionStats()

    def candidates(self, seq: Sequence) -> list[int]:
        """返回满足 retention、recent、closure 和独占约束的块下标。"""
        if seq.retained_tokens - self.block_size < self.min_retained_tokens:
            return []

        num_blocks = len(seq.block_table)
        tail_open = seq.retained_tokens % self.block_size != 0
        num_closed = num_blocks - (1 if tail_open else 0)
        end = max(0, num_closed - self.recent_window)

        return [index for index in range(end) if self.block_manager.blocks[seq.block_table[index]].ref_count == 1]

    def reclaim_one_page(self, seqs: list[Sequence]) -> int:
        """全局回收平均 importance 最低的 eligible page。"""
        self.stats.lossy_reclaim_attempts += 1

        entries: list[tuple[Sequence, int, int]] = []
        for seq in seqs:
            if seq.is_finished or not seq.block_table:
                continue
            entries.extend((seq, index, seq.block_table[index]) for index in self.candidates(seq))

        if not entries:
            return 0

        scores = self.score_provider()
        if scores is None:
            raise RuntimeError("active KV eviction 已启用，但 rank0 KV score tensor 尚未分配")

        block_ids = torch.tensor(
            [block_id for _, _, block_id in entries],
            dtype=torch.int64,
            device=scores.device,
        )
        page_scores = scores[block_ids].reshape(len(entries), -1).mean(dim=1)
        victim_seq, victim_index, _ = entries[int(page_scores.argmin().item())]

        freed = self.block_manager.evict(victim_seq, [victim_index])
        assert freed == 1, "ref_count == 1 的 active victim 必须释放一个 physical block"

        self.stats.evicted_blocks += 1
        self.stats.freed_blocks += freed
        self.stats.lossy_reclaim_successes += 1
        return freed
