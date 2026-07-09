"""有界 chunk staging 与 host chunk 池的几何契约。

KV 沿 token 轴可分割，按 chunk 流式搬运；GDN state 是一个前缀点，整份搬运。分块只改
拷贝粒度，不改发布粒度：两半仍汇入同一个 completion event。
"""

from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.hybrid_state import HybridStatePool
from myvllm.engine.hybrid_swap import HybridSwapManager, chunk_blocks_for_budget, kv_chunk_bytes


@pytest.fixture
def hybrid_config():
    return SimpleNamespace(
        layer_types=["linear_attention", "linear_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        dtype=torch.bfloat16,
    )


def _raw_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(torch.uint8).cpu()


def _make_manager(payload, scales, state_pool, max_checkpoints, max_blocks, chunk_blocks, host_chunks=None):
    """pin_memory 只接受 CPU 分配，构造期必须把默认 device 还原成 CPU。"""
    previous_default = torch.get_default_device()
    torch.set_default_device(torch.device("cpu"))
    try:
        return HybridSwapManager(
            payload, scales, state_pool, max_checkpoints, max_blocks, chunk_blocks, host_chunks
        )
    finally:
        torch.set_default_device(previous_default)


def test_kv_chunk_bytes_counts_payload_and_scale_pages():
    payload = torch.zeros((2, 3, 7, 16, 4, 8), dtype=torch.bfloat16)
    scales = torch.zeros((2, 3, 7, 16, 4), dtype=torch.float32)
    per_block_payload = 2 * 3 * 16 * 4 * 8 * 2
    per_block_scale = 2 * 3 * 16 * 4 * 4
    assert kv_chunk_bytes(payload, None, 5) == per_block_payload * 5
    assert kv_chunk_bytes(payload, scales, 5) == (per_block_payload + per_block_scale) * 5


@pytest.mark.gpu
@pytest.mark.parametrize("payload_dtype", [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
def test_multi_chunk_checkpoint_round_trips_bitwise_with_partial_tail(payload_dtype, hybrid_config):
    """5 个 block 跨 3 个 chunk（2/2/1），恢复到另一组物理页后逐字节相同。"""
    device = torch.device("cuda")
    payload = torch.empty((2, 2, 12, 16, 2, 4), dtype=payload_dtype, device=device)
    payload.copy_(torch.randn(payload.shape, dtype=torch.bfloat16, device=device))
    scales = (
        None
        if payload_dtype is torch.bfloat16
        else torch.randn((2, 2, 12, 16, 2), dtype=torch.float32, device=device)
    )
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    seq_id = 601
    source_slot = state_pool.reserve_slot(seq_id)
    state_pool.recurrent_states[:, source_slot].copy_(
        torch.randn(state_pool.recurrent_states[:, source_slot].shape, dtype=torch.float32, device=device)
    )
    expected_recurrent = state_pool.recurrent_states[:, source_slot].clone()

    source_blocks = [0, 2, 4, 6, 8]
    destination_blocks = [1, 3, 5, 7, 9]
    source_index = torch.tensor(source_blocks, device=device)
    destination_index = torch.tensor(destination_blocks, device=device)
    expected_payload = payload.index_select(2, source_index).clone()
    expected_scales = None if scales is None else scales.index_select(2, source_index).clone()

    manager = _make_manager(payload, scales, state_pool, 1, 5, chunk_blocks=2)
    assert manager.chunk_blocks == 2
    assert manager._num_chunks(5) == 3

    manager.start_swap_out(seq_id, generation=1, block_ids=source_blocks)
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=1)
    manager.release_source(seq_id, generation=1)

    payload.zero_()
    if scales is not None:
        scales.zero_()
    torch.cuda.synchronize(device)
    manager.start_restore(seq_id, generation=1, block_ids=destination_blocks)
    torch.cuda.synchronize(device)
    assert manager.poll_restore(seq_id, generation=1)
    manager.wait_for_restore(seq_id, generation=1)

    assert torch.equal(
        _raw_bytes(payload.index_select(2, destination_index)), _raw_bytes(expected_payload)
    )
    if scales is not None:
        assert expected_scales is not None
        assert torch.equal(
            _raw_bytes(scales.index_select(2, destination_index)), _raw_bytes(expected_scales)
        )
    destination_slot = state_pool.slot_for(seq_id)
    assert torch.equal(
        _raw_bytes(state_pool.recurrent_states[:, destination_slot]), _raw_bytes(expected_recurrent)
    )
    manager.complete_restore(seq_id, generation=1)


@pytest.mark.gpu
def test_gpu_staging_is_one_chunk_and_independent_of_max_model_len(hybrid_config):
    """staging 只随 chunk_blocks 变化；把 checkpoint 上限放大 32 倍不增加显存。"""
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 256, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)

    small = _make_manager(payload, None, state_pool, 1, max_blocks=8, chunk_blocks=4)
    large = _make_manager(payload, None, state_pool, 1, max_blocks=256, chunk_blocks=4)
    assert small.payload_staging.shape == large.payload_staging.shape
    assert small.payload_staging.shape[2] == 4
    # host 侧仍按最坏情况配足，但它是 pinned 主存而不是 HBM。
    assert large.host_chunk_capacity == 64
    assert small.host_chunk_capacity == 2


@pytest.mark.gpu
def test_host_chunk_pool_is_bounded_and_returned_on_completion(hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 8, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    seq_id = 611
    state_pool.reserve_slot(seq_id)
    manager = _make_manager(payload, None, state_pool, 1, 4, chunk_blocks=1)
    assert manager.host_chunk_capacity == 4

    manager.start_swap_out(seq_id, generation=1, block_ids=[0, 1, 2])
    assert len(manager._free_chunks) == 1
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=1)
    manager.release_source(seq_id, generation=1)
    torch.cuda.synchronize(device)
    manager.start_restore(seq_id, generation=1, block_ids=[4, 5, 6])
    torch.cuda.synchronize(device)
    assert manager.poll_restore(seq_id, generation=1)
    manager.wait_for_restore(seq_id, generation=1)
    manager.complete_restore(seq_id, generation=1)
    assert len(manager._free_chunks) == 4


@pytest.mark.gpu
def test_chunk_pool_exhaustion_raises_without_leaking_the_checkpoint_lease(hybrid_config):
    """chunk 不足走既有显式 overflow；lease 必须还回，否则重复 overflow 会漏干池子。"""
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 8, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    first, second = 621, 622
    state_pool.reserve_slot(first)
    state_pool.reserve_slot(second)
    manager = _make_manager(payload, None, state_pool, 2, 4, chunk_blocks=1, host_chunks=4)

    manager.start_swap_out(first, generation=1, block_ids=[0, 1, 2])
    assert len(manager._free_leases) == 1
    with pytest.raises(RuntimeError, match="host chunk pool 不足"):
        manager.start_swap_out(second, generation=1, block_ids=[3, 4])
    # lease 与 chunk 都没有被这次失败吞掉。
    assert len(manager._free_leases) == 1
    assert len(manager._free_chunks) == 1
    assert (second, 1) not in manager._records
    manager.start_swap_out(second, generation=1, block_ids=[3])
    assert len(manager._free_chunks) == 0
    torch.cuda.synchronize(device)


@pytest.mark.gpu
def test_host_budget_below_one_full_checkpoint_is_rejected(hybrid_config):
    """预算不足以容纳一个满长度 checkpoint 时启动即失败，不留到首次抢占才暴露。"""
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 8, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    with pytest.raises(ValueError, match="不足以容纳一个满长度"):
        _make_manager(payload, None, state_pool, 1, 8, chunk_blocks=2, host_chunks=3)


@pytest.mark.gpu
def test_missing_gdn_slot_does_not_drain_the_lease_or_chunk_pools(hybrid_config):
    """校验失败必须发生在领取资源之前。

    scheduler 把 ``start_swap_out`` 的 RuntimeError 兜成 recompute，所以在持有 lease
    或 chunk 之后才抛会静默漏干两个池，让后续抢占永久退化。
    """
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 8, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    manager = _make_manager(payload, None, state_pool, 1, 4, chunk_blocks=1)
    leases, chunks = len(manager._free_leases), len(manager._free_chunks)

    with pytest.raises(RuntimeError, match="没有已分配的 GDN state slot"):
        manager.start_swap_out(999, generation=1, block_ids=[0, 1])
    assert len(manager._free_leases) == leases
    assert len(manager._free_chunks) == chunks

    # 池子没被那次失败污染：正常请求仍能完整走完。
    state_pool.reserve_slot(999)
    manager.start_swap_out(999, generation=1, block_ids=[0, 1])
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(999, generation=1)


def test_chunk_budget_holds_staging_bytes_steady_across_block_sizes():
    """staging 的字节上界不得随 kvcache_block_size 漂移。

    Qwen3.5 的 fp16 KV 在 Config 期被强制为 block_size=256，是默认 16 的十六倍；
    若预算以块数表达，同一个默认值会让 staging 相差十六倍——正好把有界 staging
    这件事撤销掉。
    """
    budget = 16 * 2**20
    for block_size in (16, 64, 256):
        # (2, 8 层, num_blocks, block_size, 4 KV heads, 256 head_dim) BF16
        payload = torch.zeros((2, 8, 64, block_size, 4, 256), dtype=torch.bfloat16)
        blocks = chunk_blocks_for_budget(payload, None, budget, max_blocks_per_checkpoint=64)
        staging_bytes = kv_chunk_bytes(payload, None, blocks)
        assert staging_bytes == budget, (block_size, blocks, staging_bytes)


def test_chunk_budget_rejects_a_budget_smaller_than_one_block():
    """预算装不下一个 block 时必须报错，不得向上取整成一块。

    搬运的最小单位是一个 block，取整会让实际 staging 超出用户给的字节数，
    「staging 受 chunk_bytes 严格约束」的契约随之失效。
    """
    payload = torch.zeros((2, 8, 64, 256, 4, 256), dtype=torch.bfloat16)
    block_bytes = kv_chunk_bytes(payload, None, 1)
    with pytest.raises(ValueError, match="装不下一个 KV block"):
        chunk_blocks_for_budget(payload, None, block_bytes - 1, max_blocks_per_checkpoint=64)
    # 正好一个 block 是可用的最小预算。
    assert chunk_blocks_for_budget(payload, None, block_bytes, max_blocks_per_checkpoint=64) == 1


def test_chunk_budget_never_exceeds_one_checkpoint():
    payload = torch.zeros((2, 8, 64, 256, 4, 256), dtype=torch.bfloat16)
    # 预算远大于一个满长度 checkpoint：不超过它。
    assert chunk_blocks_for_budget(payload, None, 2**40, max_blocks_per_checkpoint=7) == 7


@pytest.mark.gpu
def test_gdn_staging_is_shared_so_checkpoint_count_costs_no_hbm(hybrid_config):
    """提高 checkpoint 上限不得增加显存里的 GDN staging。

    staging 只是把 strided 的 `conv_states[:, slot]` 整理成连续内存的中转，与 KV chunk
    staging 一样由单条 in-order copy stream 串成序列，一份即可；host 侧才是 checkpoint
    的存放处，必须按 lease 独立。按 lease 分配 staging 会让每加一个 checkpoint 就多占
    一份完整 GDN state 的显存，实测中正是这项开销把 swap 档压到 overflow。
    """
    device = torch.device("cuda")
    payload = torch.zeros((2, 2, 32, 16, 2, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)

    few = _make_manager(payload, None, state_pool, 1, 8, chunk_blocks=4)
    many = _make_manager(payload, None, state_pool, 16, 8, chunk_blocks=4)
    assert few.conv_staging.shape == many.conv_staging.shape
    assert few.recurrent_staging.shape == many.recurrent_staging.shape
    # host 侧相反：它按 lease 线性增长，因为那是 checkpoint 真正驻留的地方。
    assert many.conv_host.shape[0] == 16
    assert many.recurrent_host.shape[0] == 16
    assert few.conv_host.shape[0] == 1
