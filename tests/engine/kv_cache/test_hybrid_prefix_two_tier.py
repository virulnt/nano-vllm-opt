"""GPU + host 两层 GDN 检查点的查找语义与 host 目录生命周期。

对应 `.superpowers/specs/2026-09-08-hybrid-prefix-v3a-host-checkpoint-design.md`
附录 A。oracle 全部由测试自己按定义写死（哪个块边界、属于哪一层），不调用
`match_checkpoint_prefix` 或 `longest_checkpointed_prefix` 反算期望值。

块大小固定 256，因此「B4」= 4 个块 = 1024 token；`hashes[i]` 是第 i 个块的链式哈希，
它作为检查点身份时覆盖前 i+1 个块。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.hybrid_prefix import (
    HostCheckpointIndex,
    HybridPrefixMatch,
    HybridStateIndex,
    match_checkpoint_prefix,
)

BLOCK_SIZE = 256
# 8 个块的链式哈希；下标 i 处的检查点覆盖前 i+1 个块
HASHES = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17]

B4 = HASHES[3]
B6 = HASHES[5]
B8 = HASHES[7]


def make_gpu(capacity=4, interval=512):
    return HybridStateIndex(capacity, interval, BLOCK_SIZE)


def make_host(capacity=4, interval=512):
    return HostCheckpointIndex(capacity, interval, BLOCK_SIZE)


def publish_gpu(index, content_hash):
    slot = index.reserve()
    assert slot != -1, "空目录的 reserve 不应失败"
    index.publish(slot, content_hash)
    return slot


def publish_host(index, content_hash):
    slot = index.reserve_capture(content_hash)
    assert slot != -1, "空目录对新 key 的 reserve_capture 不应失败"
    index.publish(slot, content_hash)
    return slot


# --------------------------------------------------------------------------
# A.2 两层匹配
# --------------------------------------------------------------------------


def test_same_boundary_in_both_tiers_prefers_gpu():
    """两层都到 B8：走本地 D2D，不为同样深度付一趟 H2D。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B8)
    publish_host(host, B8)

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(8, "gpu", B8)


def test_host_wins_when_it_reaches_the_full_kv_hit():
    """KV=B8 / GPU=B4 / CPU=B8：host 兑现全部 KV 命中，这是 V3-A 的主收益场景。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B4)
    publish_host(host, B8)

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(8, "host", B8)


def test_host_wins_partially_and_the_rest_is_recomputed():
    """KV=B8 / GPU=B4 / CPU=B6：恢复到 B6，B6→B8 仍走正常前向。

    V3-A 不承诺任意分叉处都不浪费 FA 计算；只承诺取两层里最深的那个合法边界。
    """
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B4)
    publish_host(host, B6)

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(6, "host", B6)


def test_host_miss_falls_back_to_the_existing_gpu_clamp():
    """CPU 未命中时行为必须与现在完全一样：夹到 GPU 的 B4，其余重算。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B4)

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(4, "gpu", B4)


def test_shallower_host_checkpoint_never_downgrades_the_gpu_hit():
    """CPU 比 GPU 浅时必须被忽略，不能因为「查到了」就选它。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B6)
    publish_host(host, B4)

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(6, "gpu", B6)


def test_no_checkpoint_in_either_tier_yields_none():
    gpu, host = make_gpu(), make_host()

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(0, "none", -1)


def test_checkpoint_deeper_than_the_kv_hit_is_illegal():
    """KV 只连续命中 4 块时，B8 的检查点不可用：恢复不能越过 KV 命中边界。

    越过就意味着 attention 层拿不到 [B4, B8) 段的 KV，而 GDN state 却已经吃过这些
    token，两条路径的历史长度不一致。
    """
    gpu, host = make_gpu(), make_host()
    publish_host(host, B8)

    assert match_checkpoint_prefix(HASHES[:4], gpu, host) == HybridPrefixMatch(0, "none", -1)


def test_kv_chain_truncation_clamps_the_match_to_the_shorter_chain():
    """KV 链在第 5 块断掉：host 的 B6 不合法，只能退回 GPU 的 B4。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B4)
    publish_host(host, B6)

    assert match_checkpoint_prefix(HASHES[:5], gpu, host) == HybridPrefixMatch(4, "gpu", B4)


def test_prefix_shorter_than_one_block_matches_nothing():
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, HASHES[0])
    publish_host(host, HASHES[0])

    assert match_checkpoint_prefix([], gpu, host) == HybridPrefixMatch(0, "none", -1)


def test_capturing_host_slot_is_invisible_until_published():
    """D2H 还没落完就允许命中，等于把别人的半份 state 当成完整前缀。"""
    gpu, host = make_gpu(), make_host()
    publish_gpu(gpu, B4)
    assert host.reserve_capture(B8) != -1, "预留 capture 槽位"

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(4, "gpu", B4)


def test_match_is_free_of_side_effects_so_can_allocate_retries_are_safe():
    """`can_allocate` 容量不足时会被重试；查找有副作用就会重复计账（缺陷 D1）。"""
    gpu, host = make_gpu(capacity=2), make_host(capacity=2)
    oldest_gpu = publish_gpu(gpu, B4)
    publish_gpu(gpu, HASHES[0])
    oldest_host = publish_host(host, B8)
    publish_host(host, HASHES[0])

    for _ in range(5):
        assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(8, "host", B8)

    assert (gpu.stats.lookups, gpu.stats.hits, gpu.stats.clamped_blocks) == (0, 0, 0)
    assert (host.stats.probes, host.stats.hits, host.stats.admitted) == (0, 0, 0)
    # 也不得刷新任何一层的 LRU：两个最旧的槽位仍是下一个被淘汰的
    assert gpu.reserve() == oldest_gpu
    assert host.reserve_capture(0xDEAD) == oldest_host


def test_host_disabled_matches_the_existing_gpu_only_behaviour():
    """默认路径（host 关闭）必须逐字对齐现有实现，这是回归保证。"""
    gpu = make_gpu()
    publish_gpu(gpu, B4)

    assert match_checkpoint_prefix(HASHES, gpu, None) == HybridPrefixMatch(4, "gpu", B4)
    assert match_checkpoint_prefix(HASHES, gpu) == HybridPrefixMatch(4, "gpu", B4)


def test_match_finds_boundaries_off_the_interval_grid():
    """内容驱动放置会落在任意封闭块边界上；两层查找同样不得假设固定 stride。"""
    gpu, host = make_gpu(interval=512), make_host(interval=512)
    # 前 3 个块 = 768 token，不是 512 的整数倍
    publish_host(host, HASHES[2])

    assert match_checkpoint_prefix(HASHES, gpu, host) == HybridPrefixMatch(3, "host", HASHES[2])


# --------------------------------------------------------------------------
# A.3 Host 目录生命周期
# --------------------------------------------------------------------------


def test_host_index_validates_capacity_and_interval():
    with pytest.raises(ValueError, match="capacity 必须 >= 1"):
        HostCheckpointIndex(0, 512, BLOCK_SIZE)
    with pytest.raises(ValueError, match="必须是 block size 256 的正整数倍"):
        HostCheckpointIndex(2, 384, BLOCK_SIZE)
    with pytest.raises(ValueError, match="必须是 block size 256 的正整数倍"):
        HostCheckpointIndex(2, 128, BLOCK_SIZE)


def test_reserve_capture_refuses_a_key_already_ready():
    """一次 capture 要付 49.5 MiB D2H，事后再丢等于白搬，必须提前去重。"""
    host = make_host()
    publish_host(host, B8)

    assert host.reserve_capture(B8) == -1
    assert host.stats.duplicates_dropped == 1
    assert len(host) == 1


def test_reserve_capture_refuses_a_key_already_capturing():
    host = make_host()
    first = host.reserve_capture(B8)
    assert first != -1

    assert host.reserve_capture(B8) == -1, "同一 key 的第二次 capture 是重复搬运"
    assert host.stats.duplicates_dropped == 1


def test_abort_releases_the_slot_without_publishing():
    host = make_host(capacity=1)
    slot = host.reserve_capture(B8)
    host.abort(slot)

    assert host.lookup(B8) == -1
    assert len(host) == 0
    assert host.stats.aborted == 1
    assert host.reserve_capture(B8) == slot, "abort 后同一 key 应可重新 capture"


def test_acquire_returns_an_identity_handle_not_a_bare_slot():
    """host 恢复跨若干步异步完成，只有 (slot, generation, epoch) 能拒绝 stale completion。"""
    host = make_host()
    slot = publish_host(host, B8)

    handle = host.acquire(B8)
    assert handle is not None
    assert handle.slot == slot
    assert handle.content_hash == B8
    assert handle.epoch == host.epoch
    assert host.acquire(0xDEAD) is None


def test_pinned_host_slot_is_never_evicted():
    host = make_host(capacity=1)
    publish_host(host, B8)
    handle = host.acquire(B8)

    assert host.reserve_capture(B6) == -1, "唯一槽位被钉住时只能失败，不能挪走在用内容"
    assert host.stats.reserve_failures == 1
    host.release(handle)
    assert host.reserve_capture(B6) != -1


def test_reserve_capture_evicts_the_least_recently_used_ready_slot():
    host = make_host(capacity=2)
    oldest = publish_host(host, B4)
    publish_host(host, B6)
    # 命中 B6 后 B4 才是最旧的；acquire 刷新 LRU 顺序
    handle = host.acquire(B6)
    host.release(handle)

    assert host.reserve_capture(B8) == oldest
    assert host.lookup(B4) == -1, "被淘汰的哈希必须同时从目录移除"
    assert host.stats.evictions == 1


def test_slot_generation_advances_on_reuse_and_stale_release_is_rejected():
    """槽位被淘汰后复用，旧 handle 必须报错而不是静默忽略——静默会永久泄漏 pin。"""
    host = make_host(capacity=1)
    publish_host(host, B4)
    stale = host.acquire(B4)
    host.release(stale)

    reused = host.reserve_capture(B8)
    host.publish(reused, B8)
    fresh = host.acquire(B8)
    assert fresh.slot == stale.slot, "容量为 1，必然复用同一个槽位"
    assert fresh.generation != stale.generation

    with pytest.raises(RuntimeError, match="stale"):
        host.release(stale)
    host.release(fresh)


def test_reset_requires_no_pins_and_bumps_the_epoch():
    """epoch 用来拒绝 reset 之前发起、reset 之后才回来的 capture。"""
    host = make_host()
    publish_host(host, B8)
    handle = host.acquire(B8)

    with pytest.raises(RuntimeError, match="钉住"):
        host.reset()

    host.release(handle)
    before = host.epoch
    host.reset()

    assert host.epoch != before
    assert len(host) == 0
    assert host.lookup(B8) == -1


def test_lookup_has_no_side_effects_so_retries_are_safe():
    host = make_host(capacity=2)
    oldest = publish_host(host, B4)
    publish_host(host, B6)

    for _ in range(5):
        assert host.lookup(B4) == oldest

    # 纯查询不得刷新 LRU：B4 仍是下一个被淘汰的
    assert host.reserve_capture(B8) == oldest
