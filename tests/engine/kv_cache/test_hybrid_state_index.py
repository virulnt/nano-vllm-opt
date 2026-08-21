"""GDN 前缀检查点目录的槽位生命周期与命中判定。

oracle 全部由测试自己按定义算出（LRU 顺序、边界整除），不复用被测实现的 helper。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.hybrid_prefix import HybridStateIndex, is_hybrid_model


def make_index(capacity=2, interval=512, block_size=256):
    return HybridStateIndex(capacity, interval, block_size)


def publish(index, content_hash):
    """预留 → 发布一份检查点，返回槽位。"""
    slot = index.reserve()
    assert slot != -1, "空目录的 reserve 不应失败"
    index.publish(slot, content_hash)
    return slot


def test_is_hybrid_model_only_true_with_linear_attention():
    class Cfg:
        pass

    cfg = Cfg()
    assert is_hybrid_model(cfg) is False
    cfg.layer_types = ["full_attention", "full_attention"]
    assert is_hybrid_model(cfg) is False
    cfg.layer_types = ["linear_attention", "full_attention"]
    assert is_hybrid_model(cfg) is True
    assert is_hybrid_model(None) is False


def test_interval_must_be_positive_multiple_of_block_size():
    with pytest.raises(ValueError, match="必须是 block size 256 的正整数倍"):
        HybridStateIndex(2, 384, 256)
    with pytest.raises(ValueError, match="必须是 block size 256 的正整数倍"):
        HybridStateIndex(2, 128, 256)
    with pytest.raises(ValueError, match="capacity 必须 >= 1"):
        HybridStateIndex(0, 256, 256)


def test_pending_slot_is_invisible_until_published():
    index = make_index()
    slot = index.reserve()
    assert index.lookup(0xAA) == -1, "未发布的槽位不能被命中"
    index.publish(slot, 0xAA)
    assert index.lookup(0xAA) == slot
    assert len(index) == 1


def test_abort_returns_slot_without_publishing():
    index = make_index(capacity=1)
    slot = index.reserve()
    index.abort(slot)
    assert index.lookup(0xAA) == -1
    assert len(index) == 0
    assert index.reserve() == slot, "abort 后槽位应回到空闲池"
    assert index.stats.aborted == 1


def test_duplicate_publish_keeps_first_and_frees_second():
    index = make_index(capacity=2)
    first = publish(index, 0xAA)
    second = index.reserve()
    assert second != first
    index.publish(second, 0xAA)
    assert index.lookup(0xAA) == first, "同哈希必须只留一份，否则一个前缀点占两份容量"
    assert len(index) == 1
    assert index.stats.duplicates_dropped == 1
    # 被回收的第二个槽位应可再次取用
    assert index.reserve() == second


def test_reserve_evicts_least_recently_used_published_slot():
    index = make_index(capacity=2)
    oldest = publish(index, 0xAA)
    publish(index, 0xBB)
    # 命中 0xBB 之后 0xAA 才是最旧的；acquire 会刷新 LRU 顺序
    slot_bb = index.acquire(0xBB)
    index.release(slot_bb)

    assert index.reserve() == oldest
    assert index.lookup(0xAA) == -1, "被淘汰的哈希必须同时从目录移除"
    assert index.lookup(0xBB) == slot_bb
    assert index.stats.evictions == 1


def test_pinned_slot_is_never_evicted():
    index = make_index(capacity=1)
    slot = publish(index, 0xAA)
    pinned = index.acquire(0xAA)
    assert pinned == slot
    assert index.reserve() == -1, "唯一槽位被钉住时 reserve 只能失败，不能挪走在用内容"
    assert index.stats.reserve_failures == 1
    index.release(slot)
    assert index.reserve() == slot


def test_acquire_refcount_survives_partial_release():
    index = make_index(capacity=1)
    slot = publish(index, 0xAA)
    index.acquire(0xAA)
    index.acquire(0xAA)
    index.release(slot)
    assert index.reserve() == -1, "两次 acquire 只 release 一次，槽位仍应被钉住"
    index.release(slot)
    assert index.reserve() == slot


def test_release_beyond_zero_is_rejected():
    index = make_index(capacity=1)
    slot = publish(index, 0xAA)
    with pytest.raises(RuntimeError, match="pin 计数已归零"):
        index.release(slot)


def test_longest_checkpointed_prefix_falls_back_to_the_nearest_earlier_checkpoint():
    # 只在 512 的整数倍处放检查点时，回扫结果与「snap 到 interval」一致
    index = make_index(capacity=4, interval=512, block_size=256)
    hashes = [0x10, 0x11, 0x12, 0x13, 0x14]
    publish(index, hashes[1])  # 覆盖前 2 个块
    publish(index, hashes[3])  # 覆盖前 4 个块

    # 5 个块全部 KV 命中，但只能用到第 4 块（第 5 块不是边界）
    assert index.longest_checkpointed_prefix(hashes) == 4
    # KV 只命中 3 块时退到第 2 块
    assert index.longest_checkpointed_prefix(hashes[:3]) == 2
    # KV 只命中 1 块时不足一个边界
    assert index.longest_checkpointed_prefix(hashes[:1]) == 0
    assert index.longest_checkpointed_prefix([]) == 0


def test_longest_checkpointed_prefix_returns_zero_without_checkpoint():
    index = make_index(capacity=4, interval=512, block_size=256)
    assert index.longest_checkpointed_prefix([0x10, 0x11, 0x12, 0x13]) == 0


def test_longest_checkpointed_prefix_records_nothing():
    """查找必须无副作用：容量不足时 can_allocate 会重试，记账放这里会重复计数（D1）。"""
    index = make_index(capacity=2, interval=512, block_size=256)
    publish(index, 0xBB)
    for _ in range(5):
        index.longest_checkpointed_prefix([0xAA, 0xBB])
    assert (index.stats.lookups, index.stats.hits, index.stats.clamped_blocks) == (0, 0, 0)


def test_lookup_has_no_side_effects_so_retries_are_safe():
    index = make_index(capacity=2)
    oldest = publish(index, 0xAA)
    publish(index, 0xBB)
    for _ in range(5):
        assert index.lookup(0xAA) == oldest
    # 纯查询不得刷新 LRU：0xAA 仍是最旧的那个
    assert index.reserve() == oldest


def test_reset_requires_no_pins():
    index = make_index(capacity=2)
    slot = publish(index, 0xAA)
    index.acquire(0xAA)
    with pytest.raises(RuntimeError, match="被钉住"):
        index.reset()
    index.release(slot)
    index.reset()
    assert len(index) == 0
    assert index.lookup(0xAA) == -1
    assert index.reserve() != -1


def test_lookup_finds_checkpoints_off_the_interval_grid():
    """内容驱动放置会把检查点落在任意封闭块边界上，查找不得假设固定 stride。"""
    index = make_index(capacity=4, interval=512, block_size=256)
    hashes = [0x10, 0x11, 0x12, 0x13, 0x14]
    publish(index, hashes[2])  # 覆盖前 3 个块 = 768 token，不是 512 的整数倍

    # 只丢弃第 4、5 块，而不是回退到 512 边界丢弃 3 块
    assert index.longest_checkpointed_prefix(hashes) == 3


def test_backward_scan_returns_the_deepest_checkpoint():
    index = make_index(capacity=4, interval=256, block_size=256)
    hashes = [0x10, 0x11, 0x12, 0x13]
    publish(index, hashes[0])
    publish(index, hashes[2])

    assert index.longest_checkpointed_prefix(hashes) == 3, "应取最深的那个，不是第一个"


def test_record_allocation_separates_no_prefix_from_unusable_prefix():
    index = make_index(capacity=2, interval=512, block_size=256)

    index.record_allocation(kv_hit_blocks=0, cached_blocks=0)
    assert (index.stats.lookups, index.stats.hits) == (1, 0)
    assert index.stats.clamped_blocks == 0, "没有共享前缀时不该记成稀疏保留损失"

    index.record_allocation(kv_hit_blocks=3, cached_blocks=0)
    assert (index.stats.lookups, index.stats.hits) == (2, 0)
    assert index.stats.clamped_blocks == 3, "有共享前缀却无检查点，3 个块被迫作废"

    index.record_allocation(kv_hit_blocks=5, cached_blocks=4)
    assert (index.stats.lookups, index.stats.hits) == (3, 1)
    assert index.stats.clamped_blocks == 4, "命中但被夹紧，差额继续累加"


def test_record_allocation_tracks_the_effective_hit_rate_denominator():
    """``hits / lookups`` 的分母混进了「本来就没有共享前缀」的请求，必须另记一个。"""
    index = make_index()

    index.record_allocation(kv_hit_blocks=0, cached_blocks=0)  # 无共享前缀，不进分母
    index.record_allocation(kv_hit_blocks=3, cached_blocks=0)  # 有前缀但没检查点，未兑现
    index.record_allocation(kv_hit_blocks=5, cached_blocks=4)  # 有前缀且兑现

    assert index.stats.lookups == 3
    assert index.stats.lookups_with_kv_prefix == 2
    assert index.stats.hits == 1
    # 粗命中率 1/3，有可复用内容时的真实命中率 1/2
    assert index.stats.hits / index.stats.lookups_with_kv_prefix == 0.5
    # 兑现的复用量只算被夹紧后真正跳过的块
    assert index.stats.reused_blocks == 4


def test_orphan_slots_counts_checkpoints_whose_kv_prefix_is_gone():
    index = make_index(capacity=3)
    publish(index, 111)
    publish(index, 222)
    publish(index, 333)

    assert index.orphan_slots({111: 0, 222: 1, 333: 2}) == 0, "KV 全在时没有孤儿"
    # 222 对应的 KV 块被前缀缓存回收，哈希项随之删除
    assert index.orphan_slots({111: 0, 333: 2}) == 1
    assert index.orphan_slots({}) == 3
    # 未发布的槽位不计入：pending 槽位还没有身份
    empty = make_index(capacity=2)
    empty.reserve()
    assert empty.orphan_slots({}) == 0
