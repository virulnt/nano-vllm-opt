"""V3-A P3：GDN 检查点 write-through 到 CPU 层的调度侧接线。

capture 在 **postprocess** 发起，不在 schedule：前向刚结束时 active state 正好是这个
边界的完整快照，而 ``hash_blocks`` 也已经把身份注册好，两个条件在同一时刻满足。放在
schedule 就得先预测边界哈希，多一套会与 ``hash_blocks`` 漂移的事实源。

传输本身用假 hooks 驱动，因此本文件全程无 CUDA：这里要证的是「什么时候该搬、搬失败
怎么收场、什么时候才允许被命中」，真正的字节正确性由
`tests/engine/hybrid_prefix/test_offload_transfer.py` 在 GPU 上证。

期望值按定义手算（哪个 token 边界、第几个块），不调用被测实现推导。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import make_scheduler_config

from myvllm.engine.hybrid_prefix_offload import HybridPrefixTransferQuarantined
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BLOCK_SIZE = 256
INTERVAL = 512
# layers=2、conv_dim = 2*8*2 + 4*16 = 96、kernel=4、bf16 → conv 1536 B；
# recurrent = 2 * 4 * 8 * 16 * 4 = 4096 B；一份检查点共 5632 B。
PER_CHECKPOINT = 5632


class FakeTransferHooks:
    """记录 scheduler 发出的传输请求，并让测试决定它们何时完成。"""

    def __init__(self, staging_slots: int = 1) -> None:
        self.staging_slots = staging_slots
        self.started: list[tuple[int, int]] = []
        self.released: list[int] = []
        self._in_flight: dict[int, bool] = {}

    def prefix_capture_available(self) -> bool:
        return len(self._in_flight) < self.staging_slots

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        if len(self._in_flight) >= self.staging_slots:
            return False
        self.started.append((seq_id, host_slot))
        self._in_flight[host_slot] = False
        return True

    def poll_prefix_capture(self, host_slot: int) -> bool:
        return self._in_flight[host_slot]

    def release_prefix_capture(self, host_slot: int) -> None:
        del self._in_flight[host_slot]
        self.released.append(host_slot)

    def complete_all(self) -> None:
        """测试驱动：让所有在飞传输在下一次 poll 时报完成。"""
        for host_slot in self._in_flight:
            self._in_flight[host_slot] = True


def make_scheduler(host_bytes=PER_CHECKPOINT * 4, staging_slots=1, gpu_slots=4, num_blocks=64, host_lookup=True):
    Sequence.block_size = BLOCK_SIZE
    cfg = make_scheduler_config(
        max_num_batched_tokens=8192,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=num_blocks,
        enable_prefix_cache=True,
        prefix_cache_eviction_policy="lru",
        hybrid_state_cache_slots=gpu_slots,
        hybrid_state_cache_interval=INTERVAL,
        hybrid_state_host_bytes=host_bytes,
        hybrid_state_host_staging_slots=staging_slots,
        hybrid_state_host_lookup=host_lookup,
        hf_config=SimpleNamespace(
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            dtype=torch.bfloat16,
        ),
    )
    scheduler = Scheduler(cfg)
    hooks = FakeTransferHooks(staging_slots)
    scheduler.set_hybrid_prefix_hooks(hooks)
    return scheduler, hooks


def make_seq(token_ids):
    return Sequence(list(token_ids), SamplingParams(temperature=1.0, max_tokens=10_000, ignore_eos=True))


def run_prefill(sched, seq):
    sched.add(seq)
    chunks = []
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        seqs, is_prefill = sched.schedule()
        assert seq in seqs, "序列既未完成 prefill 也未被调度，调度器停滞"
        chunks.append(seq.num_scheduled_tokens)
        sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)
    return chunks


def block_hash(sched, seq, num_blocks: int) -> int:
    """第 ``num_blocks`` 个块的链式哈希，即覆盖前 num_blocks*256 token 的检查点身份。"""
    return sched.block_manager.blocks[seq.block_table[num_blocks - 1]].hash


def test_host_tier_capacity_comes_from_the_byte_budget():
    sched, _ = make_scheduler(host_bytes=PER_CHECKPOINT * 4)

    assert sched.hybrid_host_index is not None
    assert sched.hybrid_host_index.capacity == 4
    assert sched.hybrid_host_index.interval == INTERVAL


def test_zero_budget_leaves_the_host_tier_absent():
    """默认路径不能凭空多出一个目录：关闭时连对象都不该存在。"""
    sched, hooks = make_scheduler(host_bytes=0)
    assert sched.hybrid_host_index is None

    run_prefill(sched, make_seq(range(1500)))

    assert hooks.started == [], "host 层关闭时不得发起任何传输"


def test_interval_boundary_starts_a_capture_in_postprocess():
    # 两个边界在相邻两步落下，staging 必须够两份，否则第二份会被正常跳过
    sched, hooks = make_scheduler(staging_slots=2)
    seq = make_seq(range(1500))

    run_prefill(sched, seq)

    # 1500 token 上只有 512 与 1024 两个固定间隔边界（1500 不是 512 的整数倍）
    assert [host_slot for _, host_slot in hooks.started] == [0, 1]
    assert all(seq_id == seq.seq_id for seq_id, _ in hooks.started)


def test_capture_is_invisible_until_the_transfer_completes():
    """D2H 还在飞就允许命中，等于把半份 state 当成完整前缀。"""
    sched, hooks = make_scheduler()
    seq = make_seq(range(1500))
    run_prefill(sched, seq)
    index = sched.hybrid_host_index
    boundary_hash = block_hash(sched, seq, 2)  # 512 token = 2 个块

    assert index.lookup(boundary_hash) == -1
    assert index.stats.published == 0

    hooks.complete_all()
    sched.poll_host_captures()

    assert index.lookup(boundary_hash) == 0
    assert index.stats.published >= 1
    assert hooks.released, "完成后必须交还 staging"


def test_kv_frontier_boundary_off_the_interval_grid_also_captures():
    """共享前缀短于 interval 时，固定间隔一份都落不下；CPU 层必须跟着 KV 前缀边界走。"""
    sched, hooks = make_scheduler()
    prefix = list(range(400))  # 400 < INTERVAL

    run_prefill(sched, make_seq(prefix + list(range(9000, 9040))))
    started_after_first = len(hooks.started)
    second = make_seq(prefix + list(range(9100, 9140)))
    assert run_prefill(sched, second) == [256, 184], "chunk 必须停在 KV 前缀边界上"

    # 256 不是 INTERVAL 的整数倍，这一份完全来自内容驱动放置
    assert len(hooks.started) == started_after_first + 1
    assert second.gdn.kv_frontier_tokens == 256


def test_gpu_reserve_failure_does_not_veto_the_host_capture():
    """HBM 槽位是稀缺的那一层，CPU 层容量便宜得多——前者满了不能连累后者。

    这正是 V3-A 的存在理由：GPU 目录被冲刷掉的那些边界，应当仍然进得了 CPU 层。
    """
    sched, hooks = make_scheduler(gpu_slots=1, staging_slots=4)
    gpu_index = sched.hybrid_state_index
    # 把唯一的 GPU 槽位钉住：reserve 只能失败，且不能挪走在用内容
    pinned = gpu_index.reserve()
    gpu_index.publish(pinned, 0xDEAD)
    gpu_index.acquire(0xDEAD)

    seq = make_seq(range(1500))
    run_prefill(sched, seq)

    assert gpu_index.stats.reserve_failures >= 1, "构造前提：GPU 侧确实预留失败了"
    assert [host_slot for _, host_slot in hooks.started] == [0, 1], "CPU 层仍应拿到两个边界"


def test_duplicate_boundary_is_not_transferred_twice():
    """同批两条相同请求走到同一个边界时只搬一次——一次 capture 是一整趟 D2H。

    必须让两条**并发**推进才构造得出真正的重复：串行跑第二条会先命中前缀跳到
    clamp 边界，接着在 KV 前缀边界上落一个**新**检查点，那不是重复。
    """
    sched, hooks = make_scheduler(staging_slots=4)
    # 512 = 一个 interval，正好一步跑完：调度器只允许本步首个 prefill 分块，
    # prompt 更长就会被拆到不同步里，两条也就凑不到同一批。
    tokens = list(range(INTERVAL))
    first, second = make_seq(tokens), make_seq(tokens)
    sched.add(first)
    sched.add(second)
    index = sched.hybrid_host_index

    seqs, is_prefill = sched.schedule()
    assert first in seqs and second in seqs, "构造前提：两条必须同批推进"
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    # 同一个边界只搬一次，另一条的预留被去重挡在 D2H 之前
    assert hooks.started == [(first.seq_id, 0)]
    assert index.stats.duplicates_dropped == 1


def test_staging_busy_skips_the_write_before_touching_the_directory():
    """没有 staging 是正常策略分支，而且要**在动目录之前**就放弃。

    先 reserve 再放弃会让池满时白淘汰一份 READY checkpoint（见
    ``test_capture_does_not_evict_a_valid_checkpoint_when_staging_is_unavailable``），
    所以这里连槽位都不应该预留过。
    """
    sched, hooks = make_scheduler(staging_slots=1)
    seq = make_seq(range(1500))
    index = sched.hybrid_host_index

    run_prefill(sched, seq)

    # staging 只有一份且从未完成，第二个边界必然被拒
    assert len(hooks.started) == 1
    assert index.stats.skipped_no_staging == 1
    assert index.stats.aborted == 0, "根本没预留过槽位，不该记成 abort"
    assert len(index) == 0, "两个边界都还没发布"
    # 槽位真的回到了空闲池：完成第一份后仍能继续接纳新的 capture
    hooks.complete_all()
    sched.poll_host_captures()
    assert index.stats.published == 1
    run_prefill(sched, make_seq(list(range(3000, 4500))))
    assert len(hooks.started) == 2


def test_eviction_dirty_sequence_never_captures():
    """驱逐删过中间块后哈希链前缀断裂，任何注册都会污染缓存，检查点同理。"""
    sched, hooks = make_scheduler()
    seq = make_seq(range(1500))
    sched.add(seq)
    seqs, is_prefill = sched.schedule()
    seq.eviction_dirty = True
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    assert hooks.started == []
    assert len(sched.hybrid_host_index) == 0


def test_hooks_are_required_once_the_host_tier_is_on():
    """开了 host 预算却没接 transfer owner 必须显式失败，不能静默变成不缓存。"""
    Sequence.block_size = BLOCK_SIZE
    sched, _ = make_scheduler()
    sched._hybrid_prefix_hooks = None
    seq = make_seq(range(1500))

    with pytest.raises(RuntimeError, match="hybrid prefix transfer hooks"):
        run_prefill(sched, seq)


def test_pending_capture_keeps_the_engine_from_declaring_itself_idle():
    """请求走完不等于后台 capture 走完：宣告空闲会让这趟 D2H 白付，槽位永远卡在 CAPTURING。

    修的是一个真实的空转泄漏：``generate`` 的循环条件是 ``is_finished()``，一旦它在
    capture 落地前返回 True，那份检查点就再也没人 poll，直到下一次有新请求进来。
    """
    sched, hooks = make_scheduler(staging_slots=2)
    seq = make_seq(range(INTERVAL))
    run_prefill(sched, seq)
    assert sched.abort(seq.seq_id) is True
    index = sched.hybrid_host_index

    assert sched._host_captures, "构造前提：capture 仍在飞"
    assert not sched.is_finished(), "capture 没落地就宣告空闲"
    assert sched.schedule() == ([], False), "没有可执行 sequence 时应返回空步，而不是断言崩溃"

    hooks.complete_all()
    # 落地之后就真的没活了：此时再调 schedule 属于引擎不会做的事（它以 is_finished
    # 为循环条件），所以这里直接驱动 poll。
    sched.poll_host_captures()

    assert sched.is_finished()
    assert index.stats.published == 1
    assert not sched._host_captures


def test_completion_publishes_exactly_once_even_if_polled_repeatedly():
    """重复 poll 不能重复发布：一个前缀点在目录里占两份容量是与 GPU 侧同源的缺陷。"""
    sched, hooks = make_scheduler(staging_slots=2)
    run_prefill(sched, make_seq(range(1500)))
    index = sched.hybrid_host_index
    hooks.complete_all()

    for _ in range(5):
        sched.poll_host_captures()

    assert index.stats.published == 2
    assert index.stats.duplicates_dropped == 0
    assert len(index) == 2


def test_out_of_order_completion_publishes_each_boundary_once():
    """两趟传输谁先落地不影响身份：发布用的是各自预留时定下的那个哈希。"""
    sched, hooks = make_scheduler(staging_slots=2)
    seq = make_seq(range(1500))
    run_prefill(sched, seq)
    index = sched.hybrid_host_index
    first_hash, second_hash = block_hash(sched, seq, 2), block_hash(sched, seq, 4)
    slots = [host_slot for _, host_slot in hooks.started]

    # 让后发起的那趟先完成
    hooks._in_flight[slots[1]] = True
    sched.poll_host_captures()
    assert index.lookup(second_hash) == slots[1]
    assert index.lookup(first_hash) == -1, "先发起的那趟还没落地，不能被命中"

    hooks._in_flight[slots[0]] = True
    sched.poll_host_captures()
    assert index.lookup(first_hash) == slots[0]
    assert index.stats.published == 2


def test_transfer_failure_is_not_counted_as_a_cache_miss():
    """设备错误必须与「本次没缓存成」分开计账，否则命中率会把故障吃掉。"""

    class FailingHooks(FakeTransferHooks):
        def poll_prefix_capture(self, host_slot: int) -> bool:
            raise RuntimeError("injected device failure")

    sched, _ = make_scheduler(staging_slots=2)
    sched.set_hybrid_prefix_hooks(FailingHooks(2))
    index = sched.hybrid_host_index
    seq = make_seq(range(INTERVAL))
    sched.add(seq)
    seqs, is_prefill = sched.schedule()
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    with pytest.raises(RuntimeError, match="injected device failure"):
        sched.poll_host_captures()

    assert index.stats.transfer_failures == 1
    assert index.stats.aborted == 0, "设备错误不能记进「正常跳过」那一栏"
    assert index.stats.published == 0
    assert not sched._host_captures, "失败的 capture 不能留在待发布表里"


def test_all_host_slots_pinned_skips_the_write_without_crashing():
    """整个目录都被读者钉住时，写入只能跳过——不能挪走别人正在读的内容。"""
    sched, hooks = make_scheduler(host_bytes=PER_CHECKPOINT, staging_slots=2)
    index = sched.hybrid_host_index
    first = make_seq(range(INTERVAL))
    sched.add(first)
    seqs, is_prefill = sched.schedule()
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)
    hooks.complete_all()
    sched.poll_host_captures()
    assert len(index) == 1
    # 唯一一份被一个读者钉住
    handle = index.acquire(block_hash(sched, first, 2))
    assert handle is not None
    started_before = len(hooks.started)

    run_prefill(sched, make_seq(list(range(30000, 30000 + INTERVAL))))

    assert len(hooks.started) == started_before, "无处可放时不得发起传输"
    assert index.stats.reserve_failures == 1
    index.release(handle)


def test_lookup_can_be_disabled_while_capture_keeps_running():
    """B 臂：只付写入税、不拿回填收益，用来把成本与收益拆开量化。"""
    sched, hooks = make_scheduler(staging_slots=2, host_lookup=False)
    seq = make_seq(range(1500))
    run_prefill(sched, seq)
    hooks.complete_all()
    sched.poll_host_captures()
    index = sched.hybrid_host_index

    assert index.stats.published == 2, "capture 必须照常进行"
    # 查找侧看不见 CPU 层，但目录的所有权仍在约束手上（reset 要用）
    assert sched.gdn.host_lookup is False
    assert sched.gdn.host is index
    assert sched.block_manager.constraint is sched.gdn
    assert index.stats.probes == 0, "关掉可见性时不该记探测"


# --------------------------------------------------------------------------
# code review 复现：4 条
# --------------------------------------------------------------------------


def test_schedule_tolerates_completing_the_last_capture_itself():
    """引擎循环条件就是 is_finished()，所以「本步 poll 完成最后一件事」必然由 schedule 走到。

    此前的用例直接调 poll_host_captures 绕开了真实入口，把这条路径漏了过去。
    """
    sched, hooks = make_scheduler(staging_slots=2)
    seq = make_seq(range(INTERVAL))
    run_prefill(sched, seq)
    assert sched.abort(seq.seq_id) is True
    assert not sched.is_finished()
    hooks.complete_all()

    assert sched.schedule() == ([], False), "本步 poll 完成了最后一笔工作，空步是正确结果"

    assert sched.is_finished()
    assert sched.hybrid_host_index.stats.published == 1


def test_quarantined_transfer_keeps_the_slot_and_stops_scheduling():
    """无法确认 DMA 停止时，槽位不能回空闲池，调度也不能继续。

    ``HybridPrefixTransferQuarantined`` 是 ``RuntimeError`` 的子类，被通用 except 吞掉
    就会把一块可能仍在被 DMA 写的 host 内存放回池子。
    """

    class QuarantineHooks(FakeTransferHooks):
        def poll_prefix_capture(self, host_slot: int) -> bool:
            raise HybridPrefixTransferQuarantined("无法确认 copy stream 已停止")

    sched, _ = make_scheduler(host_bytes=PER_CHECKPOINT, staging_slots=2)
    sched.set_hybrid_prefix_hooks(QuarantineHooks(2))
    index = sched.hybrid_host_index
    seq = make_seq(range(INTERVAL))
    sched.add(seq)
    seqs, is_prefill = sched.schedule()
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    with pytest.raises(HybridPrefixTransferQuarantined):
        sched.poll_host_captures()

    # 唯一的槽位仍被隔离占着，不能被下一次写入拿走
    assert index.reserve_capture(0xDEAD) == -1
    assert index.stats.transfer_failures == 0, "隔离不是普通传输失败，不能混计"
    assert not sched.is_finished(), "隔离后不能静默宣告完成，否则调用方拿不到错误"
    with pytest.raises(RuntimeError, match="隔离"):
        sched.schedule()


def test_capture_does_not_evict_a_valid_checkpoint_when_staging_is_unavailable():
    """拿不到 staging 时不能先把有效 checkpoint 淘汰掉——那是无收益的覆盖率损失。"""
    sched, hooks = make_scheduler(host_bytes=PER_CHECKPOINT * 2, staging_slots=1)
    index = sched.hybrid_host_index
    first = make_seq(range(INTERVAL))
    sched.add(first)
    seqs, is_prefill = sched.schedule()
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)
    hooks.complete_all()
    sched.poll_host_captures()
    ready_hash = block_hash(sched, first, 2)
    assert index.lookup(ready_hash) != -1
    # 占住唯一一份 staging，并把第二个槽位置为 CAPTURING
    assert hooks.start_prefix_capture(999, 1) is True
    index.reserve_capture(0xBEEF)
    assert index.reserve_capture(0xBEEF) == -1  # 确认它处于 CAPTURING

    run_prefill(sched, make_seq(list(range(40000, 40000 + INTERVAL))))

    assert index.lookup(ready_hash) != -1, "有效 checkpoint 不能为一次根本没发生的写入让路"
    assert index.stats.evictions == 0


def test_reset_clears_the_host_index_even_when_lookup_is_disabled():
    """查找可见性与 reset 所有权是两件事；混在一起会让 B 臂的 warmup 漏掉写入成本。"""
    sched, hooks = make_scheduler(staging_slots=2, host_lookup=False)
    seq = make_seq(range(1500))
    run_prefill(sched, seq)
    hooks.complete_all()
    sched.poll_host_captures()
    index = sched.hybrid_host_index
    assert len(index) == 2
    assert sched.abort(seq.seq_id) is True

    sched.block_manager.reset_prefix_cache()

    assert len(index) == 0, "reset 必须清空真实 host 目录，不管查找侧看不看得见它"
