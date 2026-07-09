import time
from copy import copy
from enum import Enum, auto
from itertools import count

from myvllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """请求在 scheduler 队列之间迁移时的主机侧状态。"""

    WAITING = auto()
    RUNNING = auto()
    SWAPPING_OUT = auto()
    SWAPPED = auto()
    RESTORING = auto()
    # 命中了 CPU 检查点、H2D 尚未落地。与 RESTORING（request swap）不同：那条路径
    # 恢复的是一个被抢占的完整请求，这条恢复的只是一段共享前缀的 GDN state。
    PREFIX_RESTORING = auto()
    FINISHED = auto()


# draft 占位值。只在「已预留槽位、worker 尚未回填」的窗口内出现在 token_ids 里，
# 取 0 而非负数是因为 token_ids 会进 embedding lookup 的下标运算路径；真正的
# 保护是 fill_draft_slots 必须在前向之前调用，见其 docstring。
_DRAFT_SLOT_PLACEHOLDER = 0


class Sequence:
    """调度器持有的一条请求序列及其分页 KV 状态。

    ``num_tokens`` 记录包含已暂存 draft 的逻辑总长度；``num_cached_tokens`` 和
    ``num_scheduled_tokens`` 分别表示已写入 KV cache 与本轮待执行的 token 数。
    驱逐只压缩物理块表，不改变 token 的绝对位置，因此物理寻址必须使用
    ``retained_tokens``，RoPE 与停止条件仍使用逻辑总长度。
    """

    # 与 Config.kvcache_block_size 默认值同步；引擎及每个 spawn worker 都会按自身
    # config 覆盖该值。只有绕过引擎/worker 初始化直接构造 Sequence 的场景（测试、
    # 工具脚本）会用到这个默认值，否则物理寻址会静默按错误的块大小计算。
    block_size = 16
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params: SamplingParams | None = None):
        if sampling_params is None:
            sampling_params = SamplingParams()
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.swap_generation = 0
        self.swap_num_blocks = 0
        # 这条外部请求的逻辑访问时刻，构造后不可变。它不表示 engine 内部的重试、
        # 抢占或恢复时刻：若在 preempt 里刷新，系统越忙 → 抢占越多 → 块看起来越
        # 「新」→ 越不易被淘汰，等于把 scheduler pressure 混进 cache reuse 模型。
        # 取构造时刻（≈ 请求到达）而非入场时刻，也让入场排队不污染 reuse interval。
        self.cache_access_time = time.monotonic()
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        self.draft_tokens: list[int] = []
        # 发生过任何驱逐后置位：哈希链前缀断裂，本序列不再注册精确前缀。
        self.eviction_dirty = False
        # 整页驱逐蒸发的 token 数（块大小整数倍）。RoPE 位置按真实序号增长，
        # 物理寻址（槽位、块数、解码上下文长度）一律由保留长度驱动。
        self.num_evicted_tokens = 0
        # eagle3 专用：本序列是否禁止投机。前缀缓存命中会让被命中位置的融合特征
        # 在本次前向里根本不存在，draft KV 因此缺一段历史；按 Stage B 设计 §4.5
        # 的二选一，这里取"显式禁用该序列的投机"，而不是拿残缺历史继续投机。
        # 由 Scheduler 在分配 block 时写入（它是 Sequence 状态的唯一写入者）。
        self.speculation_disabled = False
        # GDN 前缀检查点槽位，-1 表示无。load 由 BlockManager 在前缀命中时写入、
        # ModelRunner 在本次前向前消费；save 由 Scheduler 在本步末尾正好落在检查点
        # 边界时预留、ModelRunner 在前向后写回。两者都由 Scheduler 在 postprocess
        # 里清零并归还 pin——Sequence 状态的唯一写入者仍是 Scheduler。
        self.hybrid_state_load_slot = -1
        self.hybrid_state_save_slot = -1
        # 两层查找的结论：命中落在哪一层、边界那个块的链式哈希。由 BlockManager 在
        # can_allocate 里幂等写入（容量不足会重试，重复写同一个值无副作用）。
        self.hybrid_prefix_tier = "none"
        # 已 pin 住的 CPU 检查点身份，None 表示本请求不走 host 恢复。
        self.hybrid_prefix_handle = None
        # H2D 落地后才会成为 num_cached_tokens 的那个边界。**在此之前它不是**——
        # num_cached_tokens 的含义是「这一段可以直接跳过前向」，而 state 还没到位。
        self.hybrid_prefix_pending_tokens = 0
        # 内容驱动放置：本请求的 KV 前缀命中到此为止（token 数，块对齐），-1 表示
        # 一块都没命中。**这不是「内容分叉点」**——`can_allocate` 的链式哈希匹配停在
        # 这里可能有三种原因：真的分叉、该块已被前缀缓存淘汰、或该内容从未被播种过。
        # 但作为检查点位置它对三种原因都成立：这一段接下来由本请求自己 prefill 并
        # 注册 KV 块，前向结束后该位置必定存在完整 KV 前缀，检查点因此可兑现。
        self.hybrid_state_kv_frontier_tokens = -1
        self.temperature = sampling_params.temperature
        self.top_p = sampling_params.top_p
        self.top_k = sampling_params.top_k
        self.min_p = sampling_params.min_p
        self.presence_penalty = sampling_params.presence_penalty
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def retained_tokens(self):
        return self.num_tokens - self.num_evicted_tokens

    @property
    def num_blocks(self):
        # 保留长度驱动：未驱逐时与真实长度一致；驱逐后块表紧凑化，
        # 保持「除尾块外全满」不变式，块数即保留 token 的覆盖数。
        return (self.retained_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.retained_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def begin_hybrid_swap(self) -> int:
        """冻结 source block count 并创建防陈旧 completion 的 generation。"""
        if not self.block_table:
            raise RuntimeError("hybrid swap 需要非空 source block table")
        self.swap_num_blocks = len(self.block_table)
        self.swap_generation += 1
        return self.swap_generation

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def stage_drafts(self, draft: list[int]) -> None:
        """把候选 token 暂存进逻辑序列，供一次变长 decode 验证。"""
        self.draft_tokens = list(draft)
        self.token_ids.extend(draft)
        self.num_tokens = len(self.token_ids)
        if self.token_ids:
            self.last_token = self.token_ids[-1]

    def reserve_draft_slots(self, k: int) -> None:
        """为 worker 侧生成的 draft 预留 ``k`` 个占位槽。

        eagle3 的 draft 依赖上一次目标前向的融合特征和一次 GPU 前向，只能在
        worker 侧算出来（见 Stage B 设计 §4.1）。engine 进程因此只预留长度：
        ``postprocess_speculative`` / ``commit_verified`` / ``_truncate_on_stop``
        全程只读 ``len(draft_tokens)``，从不读 draft 的 token 值。

        与 ``stage_drafts`` 的两处刻意差异：占位值不是真实提案，所以不更新
        ``last_token``——worker 要靠它定位「最后一个已提交 token」作为 draft
        递推的种子；且要求调用前没有未决 draft，避免重复预留。

        Args:
            k: 本步预留槽位数，不超过 ``Config.num_speculative_tokens``；组合
                PagedEviction 时可能因下一个 block closure 动态缩短。

        Raises:
            AssertionError: ``k < 1``，或本序列已有未提交的 draft。
        """
        assert k >= 1, f"预留槽位数必须 >= 1，收到 {k}"
        assert not self.draft_tokens, f"seq {self.seq_id} 已有 {len(self.draft_tokens)} 个未提交 draft，不能重复预留"
        self.draft_tokens = [_DRAFT_SLOT_PLACEHOLDER] * k
        self.token_ids.extend(self.draft_tokens)
        self.num_tokens = len(self.token_ids)

    def fill_draft_slots(self, drafts: list[int]) -> None:
        """worker 侧用真实 draft 覆盖 ``reserve_draft_slots`` 留下的占位值。

        必须在目标前向构造 ``input_ids`` **之前**调用：前向直接读
        ``token_ids``，占位值不换掉就会让目标模型验证一段全是 0 的假 draft。

        Args:
            drafts: 真实 draft token id，长度必须与预留槽位数一致。

        Raises:
            AssertionError: 长度与预留数不符。
        """
        n = len(self.draft_tokens)
        assert len(drafts) == n, f"draft 数 {len(drafts)} 与预留槽位 {n} 不一致"
        if n == 0:
            return
        self.token_ids[self.num_tokens - n :] = drafts
        self.draft_tokens = list(drafts)

    def last_committed_token(self) -> int:
        """已提交（非 draft 占位）的最后一个 token，用作 draft 递推的种子。"""
        return self.token_ids[self.num_tokens - len(self.draft_tokens) - 1]

    def drop_drafts(self) -> None:
        """撤销未执行的候选 token，恢复到提案前的逻辑长度。"""
        if self.draft_tokens:
            del self.token_ids[len(self.token_ids) - len(self.draft_tokens) :]
            self.num_tokens = len(self.token_ids)
            self.last_token = self.token_ids[-1]
        self.draft_tokens = []

    def commit_verified(self, accepted: list[int]) -> None:
        """用验证通过的 token 替换整段暂存 draft。"""
        # 先撤销暂存的 draft（回到验证前长度），再追加接受结果
        pre = self.num_tokens - len(self.draft_tokens)
        del self.token_ids[pre:]
        self.token_ids.extend(accepted)
        self.num_tokens = len(self.token_ids)
        self.last_token = self.token_ids[-1]
        self.draft_tokens = []

    def __getstate__(self):
        # prefill 传完整 token_ids；decode/验证只传 query 段（num_cached 之后的
        # 已提交末 token + 暂存 draft），worker 侧 prepare_prefill 需要按绝对下标切片。
        # num_evicted_tokens 随行：worker 侧槽位与解码上下文长度由保留长度推导。
        tokens = self.token_ids if self.is_prefill else self.token_ids[self.num_cached_tokens :]
        return (
            self.seq_id,
            self.is_prefill,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.num_evicted_tokens,
            self.block_table,
            self.hybrid_state_load_slot,
            self.hybrid_state_save_slot,
            tokens,
        )

    def __setstate__(self, state):
        (
            self.seq_id,
            self.is_prefill,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.num_evicted_tokens,
            self.block_table,
            self.hybrid_state_load_slot,
            self.hybrid_state_save_slot,
            tokens,
        ) = state
        self.draft_tokens = []
        if self.is_prefill:
            self.token_ids = tokens
        else:
            # 用占位补齐绝对下标，使 seq[num_cached:num_cached+num_scheduled] 命中 query 段
            self.token_ids = [0] * self.num_cached_tokens + tokens
        self.last_token = self.token_ids[-1]
