"""V3-A P4：从 CPU 检查点边界异步回填（boundary backfill admission）。

要证的是 §1 那张表真的成立，而不只是「查得到」：

    KV=B8 / GPU=B4 / CPU=B8 → 从 B8 前向
    KV=B8 / GPU=B4 / CPU=B6 → 从 B6 前向，B6→B8 正常重算
    KV=B8 / GPU=B4 / CPU miss → 维持现有 B4 clamp

外加三条安全性质：恢复未完成的请求不得进入 batch、``num_cached_tokens`` 在 H2D 落地前
不得声称可执行、等待期间 ``[0,C*)`` 的 KV 引用必须被持有。

传输用假 hooks 驱动，本文件无 CUDA；字节正确性由
`tests/engine/hybrid_prefix/test_offload_transfer.py` 在 GPU 上证。块边界与 token 数
全部按定义手算（B8 = 8 块 = 2048 token）。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.hybrid_prefix_offload import HybridPrefixTransferQuarantined
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams

BLOCK_SIZE = 256
INTERVAL = 512
PER_CHECKPOINT = 5632
# 共享前缀 8 个完整块；之后每条请求接一段各不相同的尾巴
SHARED_TOKENS = 8 * BLOCK_SIZE


class FakeTransferHooks:
    """记录 scheduler 发出的传输请求，并让测试决定它们何时完成。"""

    def __init__(self, staging_slots: int = 2, active_slots: int = 4) -> None:
        self.staging_slots = staging_slots
        self.active_slots = active_slots
        self.captures: list[tuple[int, int]] = []
        self.restores: list[tuple[int, int]] = []
        self.finished: list[tuple[int, int]] = []
        self.cancelled: list[tuple[int, int]] = []
        self.released: list[int] = []
        self._in_flight: dict[int, bool] = {}
        self._restores: dict[tuple[int, int], bool] = {}
        # C 臂的同步路径会自旋等待，需要传输在启动时就是完成态
        self.complete_on_start = False
        self._active: set[int] = set()

    # ---- capture ----

    def prefix_capture_available(self) -> bool:
        return len(self._in_flight) < self.staging_slots

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        if len(self._in_flight) >= self.staging_slots:
            return False
        self.captures.append((seq_id, host_slot))
        self._in_flight[host_slot] = False
        return True

    def release_prefix_capture(self, host_slot: int) -> None:
        del self._in_flight[host_slot]
        self.released.append(host_slot)

    # ---- restore ----

    def prefix_restore_available(self) -> bool:
        return len(self._in_flight) + len(self._restores) < self.staging_slots and len(self._active) < self.active_slots

    def start_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        if not self.prefix_restore_available():
            return False
        self.restores.append((seq_id, host_slot))
        # 按 (seq_id, host_slot) 索引：一份 host 检查点会被多个请求同时读，
        # 只按槽位号索引会让后来的那趟覆盖前一趟。
        self._restores[seq_id, host_slot] = self.complete_on_start
        self._active.add(seq_id)
        return True

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        return self._restores[seq_id, host_slot]

    def finish_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        del self._restores[seq_id, host_slot]
        self._active.discard(seq_id)
        self.finished.append((seq_id, host_slot))

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self._restores.pop((seq_id, host_slot), None)
        self._active.discard(seq_id)
        self.cancelled.append((seq_id, host_slot))

    # ---- 共用 ----

    def poll_prefix_capture(self, host_slot: int) -> bool:
        return self._in_flight[host_slot]

    def complete_all(self) -> None:
        for host_slot in self._in_flight:
            self._in_flight[host_slot] = True
        for key in self._restores:
            self._restores[key] = True


def make_scheduler(host_bytes=PER_CHECKPOINT * 8, staging_slots=2, gpu_slots=8, num_blocks=128, sync_restore=False):
    Sequence.block_size = BLOCK_SIZE
    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        eos=-1,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=num_blocks,
        enable_prefix_cache=True,
        prefix_cache_eviction_policy="lru",
        hybrid_state_cache_slots=gpu_slots,
        hybrid_state_cache_interval=INTERVAL,
        hybrid_state_host_bytes=host_bytes,
        hybrid_state_host_staging_slots=staging_slots,
        hybrid_state_host_sync_restore=sync_restore,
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
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        seqs, is_prefill = sched.schedule()
        assert seq in seqs, "序列既未完成 prefill 也未被调度，调度器停滞"
        sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)


def seed_and_force_tiers(sched, hooks, *, gpu_blocks, host_blocks):
    """播种一条长请求，再把两层目录调成指定深度，返回共享 token 与块哈希。

    调深度用的是两个目录自己的公开接口（reset / reserve / publish），不碰内部结构；
    直接构造是为了让「GPU 到哪、CPU 到哪」成为测试写死的前提，而不是靠淘汰时序碰出来。
    """
    shared = list(range(SHARED_TOKENS))
    seed = make_seq(shared + list(range(70000, 70300)))
    run_prefill(sched, seed)
    hooks.complete_all()
    sched.poll_host_captures()
    hashes = [sched.block_manager.blocks[block_id].hash for block_id in seed.block_table]
    # 播种请求用完即撤：留着它继续 decode 会污染「本步调度了谁」这类断言。
    # deallocate 只归还引用，块哈希仍留在前缀缓存里可被命中。
    sched.abort(seed.seq_id)

    gpu = sched.hybrid_state_index
    gpu.reset()
    if gpu_blocks:
        gpu.publish(gpu.reserve(), hashes[gpu_blocks - 1])
    host = sched.hybrid_host_index
    host.reset()
    if host_blocks:
        content_hash = hashes[host_blocks - 1]
        host.publish(host.reserve_capture(content_hash), content_hash)
    return shared, hashes


def follower(shared, tag):
    """与 shared 共享全部 8 个完整块、之后分叉的请求。"""
    return make_seq(shared + list(range(tag, tag + 300)))


def test_host_backfill_recovers_the_full_kv_hit():
    """KV=B8 / GPU=B4 / CPU=B8：真正从 B8 前向，8 个块的重算全部省掉。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)

    seqs, _ = sched.schedule()

    assert second not in seqs, "H2D 未完成的请求不能进模型 batch"
    assert second.status is SequenceStatus.PREFIX_RESTORING
    assert second.num_cached_tokens == 0, "restore 落地前不得声称已经可执行"
    assert [seq_id for seq_id, _ in hooks.restores] == [second.seq_id]

    hooks.complete_all()
    seqs, _ = sched.schedule()

    assert second in seqs
    assert second.status is SequenceStatus.WAITING or second.status is SequenceStatus.RUNNING
    assert second.num_cached_tokens == 8 * BLOCK_SIZE == 2048
    assert hooks.finished == [(second.seq_id, hooks.restores[0][1])]
    # 只剩尾巴要跑：2348 - 2048 = 300
    assert second.num_scheduled_tokens == 300


def test_host_backfill_stops_at_the_checkpoint_it_actually_has():
    """KV=B8 / GPU=B4 / CPU=B6：恢复到 B6，B6→B8 仍走正常前向。

    V3-A 不承诺任意分叉处都不浪费计算，只承诺取两层里最深的那个合法边界。
    """
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=6)
    second = follower(shared, 80000)
    sched.add(second)

    sched.schedule()
    hooks.complete_all()
    seqs, _ = sched.schedule()

    assert second in seqs
    assert second.num_cached_tokens == 6 * BLOCK_SIZE == 1536
    # 1536 → 2348 还剩 812，但 chunk 会停在 2048 这个检查点边界上
    assert second.num_scheduled_tokens == 2048 - 1536


def test_host_miss_keeps_the_existing_gpu_clamp():
    """CPU 没有更深的那一份时，行为必须与现在逐字一致：夹到 B4，不发起任何传输。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=0)
    second = follower(shared, 80000)
    sched.add(second)

    seqs, _ = sched.schedule()

    assert second in seqs, "GPU 命中是同步载入，不需要等待"
    assert second.num_cached_tokens == 4 * BLOCK_SIZE == 1024
    assert hooks.restores == []
    assert second.hybrid_state_load_slot != -1, "仍走 GPU 检查点载入路径"


def test_same_depth_in_both_tiers_stays_on_gpu():
    """同样深度不付一趟 H2D。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=8, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)

    seqs, _ = sched.schedule()

    assert second in seqs
    assert hooks.restores == []
    assert second.num_cached_tokens == 8 * BLOCK_SIZE


def test_kv_prefix_stays_referenced_while_the_restore_is_in_flight():
    """等待期间 [0,C*) 的 KV 不能变成 replacement victim，否则恢复出来无处可用。"""
    sched, hooks = make_scheduler()
    shared, hashes = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)

    sched.schedule()

    assert second.status is SequenceStatus.PREFIX_RESTORING
    block_manager = sched.block_manager
    for content_hash in hashes[:8]:
        block_id = block_manager.hash_to_block_id[content_hash]
        assert block_manager.blocks[block_id].ref_count > 0, "命中的前缀块必须被请求持有"
        assert block_id in block_manager.used_block_ids


def test_restore_without_transfer_capacity_defers_instead_of_downgrading():
    """没有传输资源时本步不接纳，下一步再试——不能悄悄降级成浅命中后再也回不去。"""
    sched, hooks = make_scheduler(staging_slots=1)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    # 占住唯一一份 staging
    assert hooks.start_prefix_capture(999, 7) is True
    second = follower(shared, 80000)
    sched.add(second)

    seqs, _ = sched.schedule()

    assert second not in seqs
    assert second.status is SequenceStatus.WAITING, "没接纳就该原样留在队列里"
    assert second.num_cached_tokens == 0
    assert not second.block_table, "未接纳的请求不得持有任何 block"
    assert hooks.restores == []

    hooks.complete_all()
    hooks.release_prefix_capture(7)
    sched.schedule()

    assert [seq_id for seq_id, _ in hooks.restores] == [second.seq_id]


def test_write_through_yields_staging_to_a_starved_restore():
    """周期性写入不能把待恢复请求饿死：上一步抢不到资源，这一步 capture 让位。

    构造要点：让 staging 在 schedule 与 postprocess **之间**空出来。否则「没发起
    capture」既可能是让位、也可能只是没资源，用例分辨不出这两者。
    """
    sched, hooks = make_scheduler(staging_slots=1)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    # 一条 511 token 的请求：prefill 不跨边界，下一步 decode 正好走到 512
    decoder = make_seq(list(range(50000, 50511)))
    run_prefill(sched, decoder)
    hooks.complete_all()
    sched.poll_host_captures()

    assert hooks.start_prefix_capture(999, 7) is True, "占住唯一一份 staging"
    second = follower(shared, 80000)
    sched.add(second)
    seqs, is_prefill = sched.schedule()
    assert second not in seqs and hooks.restores == [], "构造前提：恢复确实抢不到资源"

    # staging 在本步内空了出来：没有让位规则的话，下面这次 postprocess 就会把它抢走
    hooks.complete_all()
    hooks.release_prefix_capture(7)
    captures_before = len(hooks.captures)
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    assert decoder.num_cached_tokens == 512, "构造前提：decode 确实走到了检查点边界"
    assert len(hooks.captures) == captures_before, "有请求等着恢复时不得抢走 staging"

    # 让位之后恢复必须真的拿到资源
    sched.schedule()
    assert [seq_id for seq_id, _ in hooks.restores] == [second.seq_id]


def test_abort_during_restore_releases_pin_and_slot():
    """恢复中途被 abort 必须归还 host pin 与已预留的 active slot，不留泄漏。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)
    sched.schedule()
    host_slot = hooks.restores[0][1]
    index = sched.hybrid_host_index

    assert sched.abort(second.seq_id) is True

    assert hooks.cancelled == [(second.seq_id, host_slot)]
    assert not second.block_table, "KV 引用必须归还"
    assert second.seq_id in sched.dead_seq_ids
    # pin 归还后槽位可以再次被淘汰复用
    index.reset()
    assert len(index) == 0


def test_host_hit_accounting_separates_admission_from_completion():
    """查得到、拿到资源、真的兑现是三件事，合成一个数就分辨不出中间掉在哪一步。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    stats = sched.hybrid_host_index.stats
    second = follower(shared, 80000)
    sched.add(second)

    sched.schedule()
    assert (stats.hits, stats.admitted, stats.completed) == (1, 1, 0)

    hooks.complete_all()
    sched.schedule()
    assert (stats.hits, stats.admitted, stats.completed) == (1, 1, 1)
    assert stats.restored_blocks == 8, "兑现的块数只在 completed 之后记账"


# --------------------------------------------------------------------------
# P5：恢复路径的生命周期
# --------------------------------------------------------------------------


def test_two_requests_share_one_host_entry_and_both_get_restored():
    """同一份 host 检查点可以被多个请求各自恢复；pin 是计数的，不是独占的。"""
    sched, hooks = make_scheduler(staging_slots=4)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    first, second = follower(shared, 80000), follower(shared, 81000)
    sched.add(first)
    sched.add(second)
    index = sched.hybrid_host_index

    sched.schedule()
    assert {seq_id for seq_id, _ in hooks.restores} == {first.seq_id, second.seq_id}
    assert {host_slot for _, host_slot in hooks.restores} == {0}, "两条读的是同一份"

    hooks.complete_all()
    sched.schedule()

    assert first.num_cached_tokens == second.num_cached_tokens == 8 * BLOCK_SIZE
    assert index.stats.completed == 2
    assert index.stats.restored_blocks == 16
    # pin 全部归还后目录可以正常重置
    index.reset()


def test_restore_only_step_returns_empty_instead_of_asserting():
    """只剩在飞 H2D 时没有任何 sequence 可安全执行；空步返回，下一轮先 poll。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    sched.add(follower(shared, 80000))

    assert sched.schedule() == ([], False)
    assert not sched.is_finished(), "还有请求在恢复，不能宣告空闲"


def test_decode_keeps_progressing_while_a_restore_is_in_flight():
    """恢复占的是 active slot 与 staging，不该让已经在跑的请求停下来。"""
    sched, hooks = make_scheduler(staging_slots=4)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    decoder = make_seq(list(range(50000, 50400)))
    run_prefill(sched, decoder)
    restoring = follower(shared, 80000)
    sched.add(restoring)

    seqs, is_prefill = sched.schedule()

    assert decoder in seqs, "在跑的请求必须继续前进"
    assert restoring not in seqs
    assert restoring.status is SequenceStatus.PREFIX_RESTORING
    before = decoder.num_cached_tokens
    sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)
    assert decoder.num_cached_tokens > before


def test_restore_failure_is_not_counted_as_a_cache_miss():
    """H2D 出错要显式抛出并单独计账，同时归还 pin、KV 引用与 active slot。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)
    sched.schedule()
    index = sched.hybrid_host_index

    def failing_poll(seq_id: int, host_slot: int) -> bool:
        raise RuntimeError("injected device failure")

    hooks.poll_prefix_restore = failing_poll
    with pytest.raises(RuntimeError, match="injected device failure"):
        sched.poll_prefix_restores()

    assert index.stats.transfer_failures == 1
    assert index.stats.completed == 0
    assert hooks.cancelled == [(second.seq_id, 0)], "必须归还 active slot 与 staging"
    assert not second.block_table, "KV 引用必须归还"
    assert not sched.prefix_restoring
    index.reset()


def test_reset_prefix_cache_refuses_while_a_restore_holds_blocks():
    """恢复中的请求持着 KV 引用；此时重置前缀缓存必须响亮失败，不能静默清掉。"""
    sched, hooks = make_scheduler()
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)
    sched.schedule()

    with pytest.raises(AssertionError, match="在用块"):
        sched.block_manager.reset_prefix_cache()

    sched.abort(second.seq_id)
    sched.block_manager.reset_prefix_cache()
    assert len(sched.hybrid_host_index) == 0


def test_quarantined_restore_keeps_every_resource_and_stops_scheduling():
    """恢复侧隔离：destination slot 可能还在被 DMA 写，一个资源持有者都不能丢。"""
    sched, hooks = make_scheduler(staging_slots=4)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    first, second = follower(shared, 80000), follower(shared, 81000)
    sched.add(first)
    sched.add(second)
    sched.schedule()
    assert len(sched.prefix_restoring) == 2

    def quarantined(seq_id: int, host_slot: int) -> bool:
        raise HybridPrefixTransferQuarantined("无法确认 copy stream 已停止")

    hooks.poll_prefix_restore = quarantined
    with pytest.raises(HybridPrefixTransferQuarantined):
        sched.poll_prefix_restores()

    assert len(sched.prefix_restoring) == 2, "整条队列必须原样保留"
    assert hooks.cancelled == [], "不能确认停止就不能回收 destination slot"
    assert not sched.is_finished()
    with pytest.raises(RuntimeError, match="隔离"):
        sched.schedule()


def test_sync_restore_control_admits_in_the_same_step():
    """C 臂对照：就地等 H2D，请求不进恢复队列，本步直接被排上。

    它与 D 臂的唯一差别是「让不让出这一步」，因此两者的兑现块数必须相同——
    差别只应出现在时间上。
    """
    sched, hooks = make_scheduler(staging_slots=4, sync_restore=True)
    shared, _ = seed_and_force_tiers(sched, hooks, gpu_blocks=4, host_blocks=8)
    second = follower(shared, 80000)
    sched.add(second)
    # 同步路径会自旋等待，让传输在被 poll 时立刻报完成
    hooks.complete_on_start = True

    seqs, _ = sched.schedule()

    assert second in seqs, "同步恢复必须在本步就把请求排上"
    assert not sched.prefix_restoring, "同步路径不使用异步恢复队列"
    assert second.num_cached_tokens == 8 * BLOCK_SIZE
    assert second.num_scheduled_tokens == 300
    assert sched.hybrid_host_index.stats.completed == 1
    assert sched.hybrid_host_index.stats.restored_blocks == 8
