"""无 GPU 的前缀恢复边界测试；只检查 prefill 计划，不运行模型或比较 logits。"""

from myvllm.engine.hybrid.prefix import GDNCheckpointManager, HybridStateIndex
from myvllm.engine.kv.block_manager import BlockManager
from myvllm.engine.sequence import Sequence


def test_replay_starts_at_gdn_checkpoint_not_kv_frontier(monkeypatch):
    block = 16
    monkeypatch.setattr(Sequence, "block_size", block)
    index = HybridStateIndex(capacity=1, interval=2 * block, block_size=block)
    gdn = GDNCheckpointManager(index, host=None, block_size=block)
    kv = BlockManager(num_blocks=16, block_size=block, constraint=gdn)

    # A、B 前四块相同，第五块分叉。末尾再留一个 token，使第五块也参与 KV 匹配。
    shared = list(range(4 * block))
    a = Sequence(shared + [100] * (block + 1))
    b = Sequence(shared + [200] * (block + 1))

    # 构造 A 完成 prefill 后的目录：KV 全部整块已登记，GDN 只发布第二块末的快照。
    kv.allocate(a, num_cached_blocks=0)
    a.num_scheduled_tokens = len(a)
    kv.hash_blocks(a)
    key = kv.block_hash_at(a, 2 * block)
    assert key != -1
    slot = index.reserve(key)
    index.publish(slot, key, kv.chain_hashes(a, 2 * block))
    kv.deallocate(a)

    reusable, _ = kv.allocation_plan(b)
    assert b.gdn.kv_frontier_tokens == 4 * block
    assert reusable == 2
    kv.allocate(b, reusable)
    assert b.gdn.load_slot == slot

    # step_end 模式先补算第 3、4 块，再处理分叉内容；绝不能从第 5 块直接继续。
    start = b.num_cached_tokens
    count = gdn.chunk_limit(b, len(b) - start)
    assert (start, start + count) == (2 * block, 4 * block)
