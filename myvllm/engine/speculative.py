"""投机解码：验证规则 + 两种 drafter（ngram、EAGLE-3）+ worker 侧 draft 生命周期。

``rejection_verify`` 是与 drafter 实现无关的通用验证规则，ngram 与 eagle3 共用。
``NgramProposer`` / ``SharedNgramCorpus`` 是无状态的 prompt-lookup drafter，纯 CPU、
每次直接读传入的 token_ids，在 ``Scheduler.schedule()`` 里调用。

``Eagle3SeqState`` / ``Eagle3Proposer`` 是 EAGLE-3 专属的 draft 提案与持久 KV 管理，
与 ``NgramProposer`` 的根本差异是它有跨 step 的状态：
draft 需要上一次目标前向的融合特征和一份自己的持久 KV，两者都只存在于 worker 进程，
因此提案时机从 ``Scheduler.schedule()`` 迁到 ``ModelRunner.run_speculative()``
（Stage B 设计 §4.1）。

位置约定固定为：``fused[p]`` 是
target 处理完绝对位置 ``p`` 之后的 tap，draft 以 ``(fused[p-1], token[p])`` 在 RoPE
位置 ``p`` 上预测 ``token[p+1]``。因此 draft 自己的 KV 从位置 1 起步——位置 0 没有
"前一个 tap"可用，这不是可省的边界，而是该配对关系的直接后果。

``Eagle3Proposer`` 不接入 ``BlockManager``：draft KV 是每序列的普通张量，按
``release()`` 显式回收（见其 docstring 说明为什么不能靠 GC）。
"""

from collections import OrderedDict
from dataclasses import dataclass

import torch


def max_speculative_drafts_before_eviction_boundary(
    retained_tokens: int, block_size: int, configured_k: int
) -> int:
    """返回在下一个 PagedEviction closure 前可暂存的最大 draft 数。

    query 包含最后一个已提交 token，因此 draft 上限比到边界的 token 距离少一。
    到达边界的 step 退化为单 token target decode，避免验证跨过本应先执行的驱逐。
    """
    assert retained_tokens >= 1
    assert block_size >= 1
    assert configured_k >= 1
    distance = block_size - retained_tokens % block_size
    if distance == 0:  # 取模定义下不可达，保留为边界公式的防御。
        distance = block_size
    return min(configured_k, max(0, distance - 1))


def rejection_verify(
    draft_tokens: list[int], probs: torch.Tensor, sampler, temperature: float = 1.0
) -> list[int]:
    """验证确定性 drafter 的提案并返回已接受 token。

    Args:
        draft_tokens: 顺序 draft 提案，长度为 ``d``。
        probs: 温度采样时为 ``(d + 1, vocab)`` 概率；贪心时只读取各行 argmax。
        sampler: 残差或 bonus token 的采样器。
        temperature: 0 时走无随机性的贪心验证。

    Returns:
        长度在 ``[1, d + 1]`` 的已接受 token 列表。
    """
    d = len(draft_tokens)
    if temperature == 0:
        for i, token in enumerate(draft_tokens):
            target_token = int(probs[i].argmax())
            if token != target_token:
                return [*draft_tokens[:i], target_token]
        return [*draft_tokens, int(probs[d].argmax())]

    accepted: list[int] = []
    for i in range(d):
        x = draft_tokens[i]
        p_x = float(probs[i, x])
        if float(torch.rand(())) < min(1.0, p_x):
            accepted.append(x)
            continue
        # 残差重采样：relu(p - onehot(x)) 归一化 = 去掉 x 后重归一
        residual = probs[i].clone()
        residual[x] = 0.0
        residual.clamp_(min=0.0)
        total = float(residual.sum())
        if total <= 0.0:
            # 退化：p 几乎是 x 的点质量（数值边界），取除 x 外 argmax
            token = int(residual.argmax())
        else:
            token = int(sampler.sample((residual / total).unsqueeze(0))[0])
        accepted.append(token)
        return accepted
    # 全部 draft 接受（含 d==0）：bonus / 单步 decode
    bonus = int(sampler.sample(probs[d].unsqueeze(0))[0])
    accepted.append(bonus)
    return accepted


class NgramProposer:
    """Prompt-lookup 提案器：在序列自身 token 历史里找最近一次与当前后缀匹配的
    位置，拷贝其后 k 个 token 作为 draft。纯 CPU、无状态（每次读传入的 token_ids）。"""

    def __init__(self, k: int, ngram_max: int, ngram_min: int):
        assert k >= 1 and ngram_max >= ngram_min >= 1
        self.k = k
        self.ngram_max = ngram_max
        self.ngram_min = ngram_min

    def propose(self, token_ids: list[int]) -> list[int]:
        n = len(token_ids)
        # 后缀最长可取 n-1（至少留 1 个更早位置供匹配）
        max_size = min(self.ngram_max, n - 1)
        for size in range(max_size, self.ngram_min - 1, -1):
            suffix = token_ids[n - size:]
            # 从最近往前找 suffix 的更早出现（排除后缀自身 start=n-size）
            for start in range(n - size - 1, -1, -1):
                if token_ids[start:start + size] == suffix:
                    draft = token_ids[start + size:start + size + self.k]
                    if draft:
                        return draft
        return []


class SharedNgramCorpus:
    """跨序列共享的 n-gram → 延续 表。"""

    def __init__(self, k: int, ngram_max: int, ngram_min: int, max_entries: int = 65536,
                 window: int | None = None):
        self.k = k
        self.ngram_max = ngram_max
        self.ngram_min = ngram_min
        self.max_entries = max_entries
        # record 每步调用一次，只重扫尾部窗口，开销与序列总长无关。
        # 默认窗口留够 2 倍 (ngram_max + k) 余量，足以覆盖一步内新增的 token。
        self.window = window if window is not None else 4 * (ngram_max + k)
        self._table: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._table)

    def record(self, token_ids: list[int]) -> None:
        n = len(token_ids)
        lo = max(0, n - self.window)
        for size in range(self.ngram_min, self.ngram_max + 1):
            for end in range(max(size, lo), n):
                continuation = token_ids[end:end + self.k]
                if not continuation:
                    continue
                context = tuple(token_ids[end - size:end])
                self._put(context, tuple(continuation))

    def _put(self, context: tuple[int, ...], continuation: tuple[int, ...]) -> None:
        if context in self._table:
            del self._table[context]           # 重新插入以更新"最近写入"顺序
        elif len(self._table) >= self.max_entries:
            self._table.popitem(last=False)     # 淘汰最久未写入的一条
        self._table[context] = continuation

    def lookup(self, token_ids: list[int]) -> list[int]:
        n = len(token_ids)
        for size in range(min(self.ngram_max, n), self.ngram_min - 1, -1):
            context = tuple(token_ids[n - size:])
            hit = self._table.get(context)
            if hit:
                return list(hit)
        return []


@dataclass
class Eagle3SeqState:
    """一条序列的 draft 侧状态。

    Attributes:
        kv: draft 自身持久 KV ``(k, v)``，每个形状 ``(L, num_kv_heads, head_dim)``；
            ``None`` 表示还没有任何真实历史。
        fused_last: ``(1, 3*hidden_size)``，最近一次目标前向在 ``next_position - 1``
            位置的融合特征；``None`` 表示序列刚建立，还没见过任何 tap。
        next_position: 下一个 seed 的绝对位置，也就是"最后一个已提交 token"所在的位置。
    """

    kv: tuple[torch.Tensor, torch.Tensor] | None = None
    fused_last: torch.Tensor | None = None
    next_position: int = 0


class Eagle3Proposer:
    """持有 ``{seq_id: Eagle3SeqState}`` 的 EAGLE-3 chain 模式提案器。

    Args:
        model: 已加载到目标 device/dtype 的 ``Eagle3DraftModel``。
        k: 每步提案的 draft token 数。
        max_draft_kv_tokens: 单序列 draft KV 的 token 上限；超出显式报错，
            不做静默窗口截断——截断会改变 draft 看到的上下文，属于禁止的 silent fallback。
    """

    def __init__(self, model, k: int, max_draft_kv_tokens: int) -> None:
        assert k >= 1
        assert max_draft_kv_tokens >= 1
        self.model = model
        self.k = k
        self.max_draft_kv_tokens = max_draft_kv_tokens
        self.states: dict[int, Eagle3SeqState] = {}

    def release(self, seq_ids) -> None:
        """释放这些序列的 draft 状态。

        必须由调用方在 finish / abort / **preempt** 后显式触发，不能靠 GC：worker
        侧只拿到 ``Sequence`` 引用，没有任何"序列已死"的回调。preempt 尤其关键——
        ``Scheduler.preempt()`` 会 deallocate 目标 KV 并让序列重新 prefill，此时
        draft 侧的 KV 与位置全部作废；不释放不会崩，只会让后续投机基于错误历史，
        表现为接受率无声下降。

        Args:
            seq_ids: 需要释放的 seq_id，可含本提案器从未见过的 id。
        """
        for seq_id in seq_ids:
            self.states.pop(seq_id, None)

    def has_state(self, seq_id: int) -> bool:
        return seq_id in self.states

    def propose(self, seq) -> list[int]:
        """为一条已完成 prefill 的序列产出本步预留数量的 draft token。

        Args:
            seq: worker 侧的序列对象，需已预留 ``1..self.k`` 个 draft 槽。

        Returns:
            长度与 ``seq.draft_tokens`` 相同的真实词表 token id。

        Raises:
            KeyError: 该序列没有 draft 状态（调用方应先确认 ``has_state``）。
            AssertionError: 本步预留长度不在 ``[1, self.k]``。
        """
        k = len(seq.draft_tokens)
        assert 1 <= k <= self.k, (
            f"seq {seq.seq_id} 的本步 draft 数必须在 [1, {self.k}]，收到 {k}"
        )
        state = self.states[seq.seq_id]
        assert state.fused_last is not None, (
            f"seq {seq.seq_id} 的 draft 状态没有融合特征，说明 prefill 侧漏了 observe()"
        )
        # 丢弃 forward_chain 返回的 seed KV：seed 位置会在本步验证后由 advance()
        # 连同真实接受结果一起并入持久 KV。在这里就写回会让该位置进两次。
        drafts, _ = self.model.forward_chain(
            state.fused_last,
            seq.last_committed_token(),
            k,
            state.next_position,
            state.kv,
        )
        return drafts

    def advance(
        self,
        seq_id: int,
        fused_rows: torch.Tensor,
        first_position: int,
        tokens: list[int],
    ) -> None:
        """把一段**已确定**的真实位置并入 draft 的持久 KV。

        prefill 与 decode 共用这一条路径，差别只在调用方传什么区间：prefill 传本
        chunk 的全部位置，decode 只传接受前缀覆盖的位置。被拒绝的 draft 位置产生的
        tap 一律不能传进来——那些位置的输入 token 是猜错的，tap 不是真实特征。

        Args:
            seq_id: 序列 id。
            fused_rows: ``(n, 3*hidden_size)``，第 ``i`` 行是绝对位置
                ``first_position + i`` 的融合特征。
            first_position: ``fused_rows[0]`` 对应的绝对位置。
            tokens: 与 ``fused_rows`` 等长，第 ``i`` 个是绝对位置
                ``first_position + i`` 上**已提交**的真实 token。

        Raises:
            AssertionError: 行数与 token 数不符。
            RuntimeError: draft KV 超过 ``max_draft_kv_tokens``。
        """
        n = len(tokens)
        assert fused_rows.size(0) == n, (
            f"融合特征行数 {fused_rows.size(0)} 与 token 数 {n} 不一致"
        )
        if n == 0:
            return
        state = self.states.setdefault(seq_id, Eagle3SeqState())
        if state.fused_last is None:
            # 序列起点：位置 0 没有前一个 tap，第一个可用 seed 是位置 1。
            seed_fused = fused_rows[: n - 1]
            seed_tokens = tokens[1:]
            start = first_position + 1
        else:
            seed_fused = torch.cat([state.fused_last, fused_rows[: n - 1]], dim=0)
            seed_tokens = tokens
            start = first_position
        if seed_tokens:
            cached = state.kv[0].size(0) if state.kv is not None else 0
            if cached + len(seed_tokens) > self.max_draft_kv_tokens:
                raise RuntimeError(
                    f"seq {seq_id} 的 draft KV 需要 {cached + len(seed_tokens)} 个 token，"
                    f"超过 eagle3_draft_kv_max_tokens={self.max_draft_kv_tokens}"
                )
            state.kv = self.model.prime(seed_fused, seed_tokens, start, state.kv)
        # clone：调用方通常传入本次批量前向大张量 fused 的切片视图（view），
        # 不 clone 会让 state.fused_last 一直引用那整个大张量的底层存储，
        # 跨多个 decode step 阻止其被释放，形成显存泄漏。
        state.fused_last = fused_rows[n - 1 : n].clone()
        state.next_position = first_position + n
