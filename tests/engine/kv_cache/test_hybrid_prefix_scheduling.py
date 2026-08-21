"""Hybrid（linear-attention）模型开启 prefix cache 后的调度与前缀复用行为。

覆盖三件事：prefill chunk 是否被截断到 GDN 检查点边界、检查点是否只在前向完成后
才发布、以及 KV 命中长度是否被检查点边界正确夹紧。期望值全部按定义手算
（block_size / interval 的整除关系），不调用被测实现推导。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BLOCK_SIZE = 256
INTERVAL = 512


def make_scheduler(hybrid=True, enable_prefix_cache=True, interval=INTERVAL, slots=4, num_blocks=64):
    Sequence.block_size = BLOCK_SIZE
    layer_types = ["linear_attention", "full_attention"] if hybrid else ["full_attention"]
    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        eos=-1,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=num_blocks,
        enable_prefix_cache=enable_prefix_cache,
        prefix_cache_eviction_policy="lru",
        hybrid_state_cache_slots=slots,
        hybrid_state_cache_interval=interval,
        hf_config=SimpleNamespace(layer_types=layer_types),
    )
    return Scheduler(cfg)


def make_seq(token_ids):
    return Sequence(list(token_ids), SamplingParams(temperature=1.0, max_tokens=10_000, ignore_eos=True))


def run_prefill(sched, seq):
    """把一条序列排到 prefill 结束，返回每一步该序列的 num_scheduled_tokens。"""
    sched.add(seq)
    chunks = []
    while seq.num_cached_tokens < seq.num_prompt_tokens:
        seqs, is_prefill = sched.schedule()
        assert seq in seqs, "序列既未完成 prefill 也未被调度，调度器停滞"
        chunks.append(seq.num_scheduled_tokens)
        sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)
    return chunks


def test_prefill_chunks_snap_to_checkpoint_boundaries():
    sched = make_scheduler()
    seq = make_seq(range(1500))

    chunks = run_prefill(sched, seq)

    # 1500 = 512 + 512 + 476；前两段落在 512/1024 边界上，尾段是余数
    assert chunks == [512, 512, 476]
    assert seq.num_cached_tokens == 1500


def test_no_alignment_without_hybrid_state_index():
    sched = make_scheduler(hybrid=False)
    seq = make_seq(range(1500))

    assert sched.hybrid_state_index is None
    assert run_prefill(sched, seq) == [1500], "纯 attention 模型不应被检查点边界截断"


def test_checkpoints_published_once_per_boundary_and_slots_cleared():
    sched = make_scheduler()
    seq = make_seq(range(1500))
    run_prefill(sched, seq)

    index = sched.hybrid_state_index
    # 边界只有 512 与 1024 两个；1500 不是 512 的整数倍
    assert index.stats.published == 2
    assert len(index) == 2
    assert seq.hybrid_state_load_slot == -1
    assert seq.hybrid_state_save_slot == -1
    assert index._pins == {}, "本步结束后不应残留 pin"


def test_shared_prefix_reuse_is_clamped_to_checkpoint_boundary():
    sched = make_scheduler()
    first = make_seq(range(1500))
    run_prefill(sched, first)

    # 前 1500 个 token 与 first 相同，之后分叉
    second = make_seq(list(range(1500)) + list(range(9000, 9100)))
    num_cached_blocks = sched.block_manager.can_allocate(second)

    # KV 侧 blocks 0..4（0..1279 token）全部命中，但检查点只到第 4 块（1024 token）
    assert num_cached_blocks == 4
    sched.block_manager.allocate(second, num_cached_blocks)
    assert second.num_cached_tokens == 4 * BLOCK_SIZE == 1024
    assert second.hybrid_state_load_slot != -1
    assert second.hybrid_state_load_slot == sched.hybrid_state_index.lookup(
        sched.block_manager.blocks[second.block_table[3]].hash
    )


def test_pure_kv_prefix_reaches_further_than_hybrid_clamp():
    """同一段 workload 下，纯 attention 模型的命中长度严格更长——夹紧是真实代价。"""
    sched = make_scheduler(hybrid=False)
    first = make_seq(range(1500))
    run_prefill(sched, first)
    second = make_seq(list(range(1500)) + list(range(9000, 9100)))

    assert sched.block_manager.can_allocate(second) == 5


def test_prompt_shorter_than_interval_seeds_no_checkpoint_on_first_request():
    sched = make_scheduler()
    first = make_seq(range(400))
    assert run_prefill(sched, first) == [400]
    # 400 < interval，且首条请求没有任何已缓存内容可命中，两类停靠点都不产生检查点
    assert len(sched.hybrid_state_index) == 0
    assert first.hybrid_state_kv_frontier_tokens == -1

    second = make_seq(list(range(400)) + list(range(9000, 9010)))
    # block 0 的 KV 是命中的，但此刻还没有任何 GDN 检查点，只能整段重算
    assert sched.block_manager.hash_to_block_id, "第 0 块应已注册 KV 哈希"
    assert sched.block_manager.can_allocate(second) == 0


def test_short_shared_prefix_becomes_reusable_after_one_divergence():
    """共享前缀短于 interval 时，固定间隔一份检查点都落不下；KV 前缀边界补上这一段。

    这是 vLLM issue #45238 的失败模式：检查点位置由几何决定，落在共享前缀之外，
    KV 明明全命中却整段作废。代价是一次检测延迟——第二条请求负责播种。
    """
    sched = make_scheduler()
    prefix = list(range(400))  # 400 < INTERVAL(512)，固定间隔覆盖不到
    index = sched.hybrid_state_index

    run_prefill(sched, make_seq(prefix + list(range(9000, 9040))))
    assert index.stats.kv_frontier_reserved == 0, "首条请求无可命中的已缓存内容"

    second = make_seq(prefix + list(range(9100, 9140)))
    # KV 前缀边界在 block 0 末尾（256），chunk 必须停在那里才能落下检查点
    assert run_prefill(sched, second) == [256, 184]
    assert second.hybrid_state_kv_frontier_tokens == 256
    assert index.stats.kv_frontier_reserved == 1
    assert len(index) == 1

    third = make_seq(prefix + list(range(9200, 9240)))
    assert sched.block_manager.can_allocate(third) == 1
    sched.block_manager.allocate(third, 1)
    assert third.num_cached_tokens == 256, "第三条请求起，共享前缀真正被复用"


def test_kv_frontier_checkpoint_lands_off_the_interval_grid():
    """KV 前缀边界通常不是 interval 的整数倍；查找必须逐块回扫才能命中它。"""
    sched = make_scheduler()
    index = sched.hybrid_state_index
    run_prefill(sched, make_seq(range(1500)))

    second = make_seq(list(range(1500)) + list(range(9000, 9100)))
    # KV 命中 5 块（1280），检查点只到 4 块（1024）；1280 不是 512 的整数倍
    assert sched.block_manager.can_allocate(second) == 4
    assert run_prefill(sched, second) == [256, 256, 64]
    assert second.hybrid_state_kv_frontier_tokens == 1280
    assert index.stats.kv_frontier_reserved == 1
    assert index.lookup(sched.block_manager.blocks[second.block_table[4]].hash) != -1

    third = make_seq(list(range(1500)) + list(range(9300, 9400)))
    # 现在可复用前缀推进到 1280，而不再被夹回 1024
    assert sched.block_manager.can_allocate(third) == 5


def test_kv_frontier_is_cache_residency_not_content_divergence():
    """前缀边界由「KV 匹配到哪」决定，不是「内容在哪分叉」——两者可以差很远。

    second 与 first 的内容一直到 1500 都完全相同，分叉在 1500。但边界落在 1280：
    first 的第 5 块（1280..1500）是没写满的尾块，从不注册哈希，匹配只能停在那里。
    这是「从未播种」而非分叉，命名与叙述必须按前者写。
    """
    sched = make_scheduler()
    first = make_seq(range(1500))
    run_prefill(sched, first)

    second = make_seq(list(range(1500)) + list(range(9000, 9100)))
    sched.block_manager.can_allocate(second)

    divergence = 1500
    assert second.token_ids[:divergence] == first.token_ids[:divergence], "1500 之前不存在内容分叉"
    assert second.hybrid_state_kv_frontier_tokens == 1280 < divergence


def test_second_request_hits_checkpoint_and_skips_prefill_chunks():
    sched = make_scheduler()
    first = make_seq(range(1500))
    run_prefill(sched, first)

    second = make_seq(list(range(1500)) + list(range(9000, 9100)))
    chunks = run_prefill(sched, second)

    # 从检查点 1024 起算，停靠点依次是 KV 前缀边界 1280、interval 边界 1536、prompt 末尾 1600
    assert chunks == [256, 256, 64]
    assert second.num_cached_tokens == 1600
    assert sched.hybrid_state_index.stats.hits == 1
    # KV 命中 5 块但只能用 4 块，差额必须被记下来，否则分不清「没共享前缀」
    assert sched.hybrid_state_index.stats.clamped_blocks == 1


def test_capacity_one_keeps_only_the_newest_checkpoint():
    sched = make_scheduler(slots=1)
    seq = make_seq(range(1500))
    run_prefill(sched, seq)

    index = sched.hybrid_state_index
    # 容量 1：第二个边界会淘汰第一个，最终只留最新的那份
    assert len(index) == 1
    assert index.stats.evictions == 1


def test_preempt_releases_pinned_checkpoint_slots():
    sched = make_scheduler()
    first = make_seq(range(1500))
    run_prefill(sched, first)

    second = make_seq(list(range(1500)) + list(range(9000, 9100)))
    sched.block_manager.allocate(second, sched.block_manager.can_allocate(second))
    assert second.hybrid_state_load_slot != -1

    sched.preempt_recompute(second)

    assert second.hybrid_state_load_slot == -1
    assert second.hybrid_state_save_slot == -1
    assert sched.hybrid_state_index._pins == {}


@pytest.mark.parametrize("interval", [256, 512, 1024])
def test_alignment_holds_for_every_valid_interval(interval):
    sched = make_scheduler(interval=interval, slots=16)
    seq = make_seq(range(2000))
    chunks = run_prefill(sched, seq)

    assert sum(chunks) == 2000
    boundary = 0
    for chunk in chunks[:-1]:
        boundary += chunk
        assert boundary % interval == 0, f"中间 chunk 未落在 {interval} 边界上：{chunks}"
    assert len(sched.hybrid_state_index) == 2000 // interval


def test_decode_crossing_a_boundary_publishes_a_checkpoint():
    """decode 每步恰好前进 1 个 token，因此一定精确落在边界上，无需额外对齐。"""
    sched = make_scheduler()
    seq = make_seq(range(500))
    run_prefill(sched, seq)
    assert len(sched.hybrid_state_index) == 0, "500 < 512，prefill 阶段没有边界"

    # 第 12 次 decode 时 num_cached_tokens + 1 == 512
    for _ in range(12):
        seqs, is_prefill = sched.schedule()
        assert not is_prefill
        sched.postprocess(list(seqs), [7] * len(seqs), is_prefill)

    index = sched.hybrid_state_index
    assert seq.num_cached_tokens == 512
    assert index.stats.published == 1
    assert index.lookup(sched.block_manager.blocks[seq.block_table[1]].hash) != -1


def test_evicting_kv_blocks_orphans_their_gdn_checkpoints():
    """KV 块被回收后检查点仍留在目录里，成为占着 49.5 MiB 却永不可命中的死槽位。

    两侧的淘汰完全独立：``BlockManager._allocate_block`` 回收带哈希的块时删掉
    ``hash_to_block_id`` 项，检查点目录收不到任何通知。正确性不受影响（查找以 KV
    匹配为先），但槽位只有 ``hybrid_state_cache_slots`` 个，所以要能观测到。
    """
    # 池子正好装下一条 1500 token 的请求，逼出「B 必须回收 A 的全部块」
    sched = make_scheduler(num_blocks=6)
    bm = sched.block_manager
    first = make_seq(range(1500))
    run_prefill(sched, first)

    # 1500 = 5×256 + 220：前 5 块封闭并注册哈希，尾块开放不注册
    assert len(sched.hybrid_state_index) == 2, "512 与 1024 两个间隔边界各一份检查点"
    assert bm.orphan_checkpoint_slots == 0, "KV 前缀还在，两份都可兑现"

    bm.deallocate(first)
    assert bm.orphan_checkpoint_slots == 0, "deallocate 只还引用，前缀内容仍可命中"

    # 内容完全不同的请求占满整个池，A 的块全部被当作 victim 回收
    second = make_seq(range(9000, 10500))
    assert bm.can_allocate(second) == 0
    bm.allocate(second, 0)

    index = sched.hybrid_state_index
    assert not index._hash_to_slot.keys() & bm.hash_to_block_id.keys(), (
        "A 的块哈希在回收时被删除，目录里的检查点再也凑不齐 KV 前缀"
    )
    assert len(index) == 2, "检查点没有被通知，仍在目录里"
    assert bm.orphan_checkpoint_slots == 2, "两份检查点都已无对应 KV 前缀"
