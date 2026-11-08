import time
from copy import copy
from enum import Enum, auto
from itertools import count

from myvllm.engine.hybrid.prefix import GDNPrefixState
from myvllm.config import SamplingParams


class SequenceStatus(Enum):
    """请求在 scheduler 队列之间迁移时的主机侧状态。"""

    WAITING = auto()
    RUNNING = auto()
    SWAPPING_OUT = auto()
    SWAPPED = auto()
    RESTORING = auto()
    FINISHED = auto()


class Sequence:
    """调度器持有的一条请求序列及其分页 KV 状态。

    ``num_tokens`` 记录包含已暂存 draft 的逻辑总长度；``num_cached_tokens`` 和
    ``num_scheduled_tokens`` 分别表示已写入 KV cache 与本轮待执行的 token 数。
    """

    # 引擎按 Config 覆盖；直接构造 Sequence 时须自行设置，避免块寻址错误。
    block_size = 16
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params: SamplingParams | None = None):
        if sampling_params is None:
            sampling_params = SamplingParams()
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.swap_generation = 0
        self.swap_num_blocks = 0
        # 本 generation checkpoint 的链式 hash，由 block manager 首次 plan 时惰性填充；
        # 换出期间 token 历史冻结，plan / allocate / publish 与 restore 重试共用一份。
        self.swap_chain_hashes: list[int] | None = None
        # 固定为请求到达时刻，避免排队、重试或抢占刷新缓存热度。
        self.cache_access_time = time.monotonic()
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        # 本步暂存、尚待目标模型验证的 MTP draft；它们已计入 token_ids / num_tokens。
        self.draft_tokens: list[int] = []
        # 上一步 MTP 给出、下一次调度时才暂存的 draft；不计入逻辑长度。
        self.pending_drafts: list[int] = []
        # 被抢占（换出或重算）的累计次数；Scheduler 据此统计同一请求被反复抢占。
        self.num_preemptions = 0
        # 上次被抢占时的逻辑长度；再次被抢占时长度没变，说明恢复后一个 token 都没产出。
        self.num_tokens_at_preemption = -1
        # 重算抢占时已写过 KV 的最远边界；前缀命中和未处理的尾 token 不计入重算。
        self.recompute_until = 0
        # 字段约束见 GDNPrefixState；仅由 Scheduler 及其委托的 BlockManager 写入。
        self.gdn = GDNPrefixState()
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
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def begin_hybrid_swap(self) -> int:
        """冻结 source block count 并创建防陈旧 completion 的 generation。"""
        if not self.block_table:
            raise RuntimeError("hybrid swap 需要非空 source block table")
        self.swap_num_blocks = len(self.block_table)
        self.swap_chain_hashes = None
        self.swap_generation += 1
        return self.swap_generation

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def stage_drafts(self, draft: list[int]) -> None:
        """把 draft 暂存进逻辑序列，供一次 1+k 行的验证前向；``last_token`` 仍指向已提交 token。"""
        assert not self.draft_tokens, f"seq {self.seq_id} 已有 {len(self.draft_tokens)} 个未提交 draft"
        self.draft_tokens = list(draft)
        self.token_ids.extend(draft)
        self.num_tokens = len(self.token_ids)

    def drop_drafts(self) -> None:
        """撤销未执行的 draft，恢复到暂存前的逻辑长度。"""
        if self.draft_tokens:
            del self.token_ids[len(self.token_ids) - len(self.draft_tokens) :]
            self.num_tokens = len(self.token_ids)
        self.draft_tokens = []

    def commit_verified(self, accepted: list[int]) -> None:
        """用验证结果替换整段 draft：先回到暂存前长度，再追加接受前缀与 bonus token。"""
        pre = self.num_tokens - len(self.draft_tokens)
        del self.token_ids[pre:]
        self.token_ids.extend(accepted)
        self.num_tokens = len(self.token_ids)
        self.last_token = self.token_ids[-1]
        self.draft_tokens = []
