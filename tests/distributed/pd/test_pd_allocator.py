from myvllm.engine.pd_engine import FreeListAllocator


def test_alloc_and_free():
    a = FreeListAllocator(4)
    assert a.alloc(3) == [0, 1, 2]
    a.free_blocks([0, 1, 2])
    assert a.alloc(1) == [3]        # 先发未用过的 3
    assert a.alloc(1) == [0]        # 再轮到回收的


def test_ensure_grows_block_table():
    a = FreeListAllocator(8)
    bt = []
    a.ensure(bt, num_tokens=6, block_size=4)   # 需 2 块
    assert len(bt) == 2
    a.ensure(bt, num_tokens=9, block_size=4)   # 需 3 块，再加 1
    assert len(bt) == 3
