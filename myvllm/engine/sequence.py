from copy import copy
from enum import Enum, auto
from itertools import count

from myvllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """请求在 scheduler 队列之间迁移时的主机侧状态。"""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """调度器持有的一条请求序列及其分页 KV 状态。

    ``num_tokens`` 记录包含已暂存 draft 的逻辑总长度；``num_cached_tokens`` 和
    ``num_scheduled_tokens`` 分别表示已写入 KV cache 与本轮待执行的 token 数。
    驱逐只压缩物理块表，不改变 token 的绝对位置，因此物理寻址必须使用
    ``retained_tokens``，RoPE 与停止条件仍使用逻辑总长度。
    """

    # 与 Config.kvcache_block_size 默认值同步；真实引擎启动时被
    # llm_engine.py / pd_engine.py 用 `Sequence.block_size = config.kvcache_block_size`
    # 覆盖。只有绕过引擎初始化直接构造 Sequence 的场景（测试、工具脚本）会用到这个默认值，
    # 必须与 Config 默认值保持一致，否则物理寻址会静默按错误的块大小计算。
    block_size = 16
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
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
        self.temperature = sampling_params.temperature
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
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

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
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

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

    def drop_drafts(self) -> None:
        """撤销未执行的候选 token，恢复到提案前的逻辑长度。"""
        if self.draft_tokens:
            del self.token_ids[len(self.token_ids) - len(self.draft_tokens):]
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
        tokens = self.token_ids if self.is_prefill else self.token_ids[self.num_cached_tokens:]
        return (self.is_prefill, self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.num_evicted_tokens, self.block_table, tokens)

    def __setstate__(self, state):
        self.is_prefill, self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.num_evicted_tokens, self.block_table, tokens = state
        self.draft_tokens = []
        if self.is_prefill:
            self.token_ids = tokens
        else:
            # 用占位补齐绝对下标，使 seq[num_cached:num_cached+num_scheduled] 命中 query 段
            self.token_ids = [0] * self.num_cached_tokens + tokens
        self.last_token = self.token_ids[-1]
