"""块级 PagedEviction 的触发、候选选择与执行（stage4 设计 3.1–3.6）。

决策在调度器侧执行：CPU 收集候选块表下标，对 GPU 旁挂分数张量做一次
小规模 gather + 排序拷回，每序列每 block_size 步至多一次，不进前向热路径。
分数张量由融合写入核在量化前原子累加（见 store_kvcache_int8），
候选恒为整块且层数相同，总和可直接作排序键，无需归一化。
"""

from dataclasses import dataclass

import torch

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence


@dataclass
class EvictionStats:
    """收益必须分列：解引用只削减注意力读带宽，引用归零才回收显存。"""

    evicted_blocks: int = 0  # 从块表移除的块数（带宽削减口径）
    freed_blocks: int = 0  # 引用归零真实回收的块数（显存回收口径）
    prefill_evictions: int = 0  # 预填充收口触发次数
    decode_evictions: int = 0  # 解码期新块封闭触发次数
    protection_shortfalls: int = 0  # 超预算但候选不足（保护优先于预算）的次数


class PagedEvictionRunner:
    """每序列绝对保留 token 预算下的两阶段整页驱逐。

    阶段一（预填充收口）：序列转入解码的时刻一次性驱逐至预算以内；
    阶段二（解码期）：保留长度整除块大小（新块封闭）且超预算时驱逐一块。
    保护规则按优先级：沉没块（可消融）、最近 recent_window 个已封闭块、
    未封闭尾块；共享块由 BlockManager.evict 统一按解引用语义处理。
    """

    def __init__(
        self,
        block_manager: BlockManager,
        block_size: int,
        budget_tokens: int,
        recent_window: int,
        protect_sink: bool,
        score_provider,
        strategy: str = "score",
    ):
        assert budget_tokens % block_size == 0
        # score：范数比分数最低者被逐（本设计）；oldest：最旧候选被逐——
        # 配合 protect_sink=False 即滑动窗口基线，protect_sink=True 即
        # StreamingLLM 的块级等价物（实验 4.1 对照组）。
        assert strategy in ("score", "oldest")
        self.block_manager = block_manager
        self.block_size = block_size
        self.budget_blocks = budget_tokens // block_size
        self.recent_window = recent_window
        self.protect_sink = protect_sink
        # () -> float32[num_blocks]：驱逐分数张量（engine 侧绑定 rank0 runner）
        self.score_provider = score_provider
        self.strategy = strategy
        self.stats = EvictionStats()

    def candidates(self, seq: Sequence) -> list[int]:
        """可驱逐的块表下标（升序）。保护项不进入候选。"""
        num_blocks = len(seq.block_table)
        tail_open = seq.retained_tokens % self.block_size != 0
        protected_suffix = self.recent_window + (1 if tail_open else 0)
        start = 1 if self.protect_sink else 0
        end = num_blocks - protected_suffix
        return list(range(start, max(start, end)))

    def step(self, seqs: list[Sequence]) -> None:
        for seq in seqs:
            if seq.is_finished or not seq.block_table:
                continue
            if seq.num_completion_tokens == 0:
                continue  # chunked prefill 中间分片，尚未转入解码
            excess = len(seq.block_table) - self.budget_blocks
            if excess <= 0:
                continue
            # 两个触发时机都驱逐到预算以内：稳态下解码期每次封闭恰好超出
            # 一块（与论文单页驱逐一致）；抢占后重预填充等罕见路径下 excess
            # 可能大于 1，一次收敛避免慢速逼近预算。
            if seq.num_completion_tokens == 1:
                self._evict(seq, excess, "prefill")  # 预填充收口
            elif seq.retained_tokens % self.block_size == 0:
                self._evict(seq, excess, "decode")  # 新块封闭

    def _evict(self, seq: Sequence, excess: int, phase: str) -> None:
        if excess <= 0:
            return
        candidate_indices = self.candidates(seq)
        if len(candidate_indices) < excess:
            self.stats.protection_shortfalls += 1
        if self.strategy == "oldest":
            victims = candidate_indices[:excess]
        else:
            victims = self._lowest_score(seq, candidate_indices, excess)
        if not victims:
            return
        freed = self.block_manager.evict(seq, victims)
        self.stats.evicted_blocks += len(victims)
        self.stats.freed_blocks += freed
        if phase == "prefill":
            self.stats.prefill_evictions += 1
        else:
            self.stats.decode_evictions += 1

    def _lowest_score(
        self, seq: Sequence, candidate_indices: list[int], count: int
    ) -> list[int]:
        if not candidate_indices:
            return []
        count = min(count, len(candidate_indices))
        scores = self.score_provider()
        block_ids = torch.tensor(
            [seq.block_table[i] for i in candidate_indices],
            dtype=torch.int64,
            device=scores.device,
        )
        order = scores[block_ids].argsort()[:count].cpu().tolist()
        return [candidate_indices[i] for i in order]
