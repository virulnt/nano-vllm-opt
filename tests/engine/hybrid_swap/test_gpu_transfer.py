import gc
from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.hybrid_state import HybridStatePool
from myvllm.engine.hybrid_swap import HybridSwapManager, HybridTransferQuarantined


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


def _manager_budget(payload, scales, state_pool, max_checkpoints, max_blocks, chunk_blocks):
    page_bytes = (
        payload[:, :, 0].numel() * payload.element_size()
        + (0 if scales is None else scales[:, :, 0].numel() * scales.element_size())
    ) * chunk_blocks
    gdn_bytes = (
        state_pool.conv_states[:, 0].numel() * state_pool.conv_states.element_size()
        + state_pool.recurrent_states[:, 0].numel() * state_pool.recurrent_states.element_size()
    )
    pages_per_checkpoint = -(-max_blocks // chunk_blocks) + -(-gdn_bytes // page_bytes)
    return max_checkpoints * max_blocks * 8 + max_checkpoints * pages_per_checkpoint * page_bytes


@pytest.mark.gpu
@pytest.mark.parametrize("payload_dtype", [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
def test_gpu_checkpoint_keeps_source_owned_then_restores_raw_bytes(payload_dtype, hybrid_config):
    """D2H completion is the only point at which a source slot can be released."""
    device = torch.device("cuda")
    block_size, num_blocks = 16, 4
    payload = torch.empty((2, 2, num_blocks, block_size, 2, 4), dtype=payload_dtype, device=device)
    payload.copy_(torch.randn(payload.shape, dtype=torch.bfloat16, device=device))
    scales = (
        None
        if payload_dtype is torch.bfloat16
        else torch.randn((2, 2, num_blocks, block_size, 2), dtype=torch.float32, device=device)
    )
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    source_seq, interim_seq = 101, 102
    source_slot = state_pool.reserve_slot(source_seq)
    state_pool.conv_states[:, source_slot].copy_(
        torch.randn(state_pool.conv_states[:, source_slot].shape, dtype=torch.bfloat16, device=device)
    )
    state_pool.recurrent_states[:, source_slot].copy_(
        torch.randn(state_pool.recurrent_states[:, source_slot].shape, dtype=torch.float32, device=device)
    )
    source_blocks = [0, 2]
    expected_payload = payload.index_select(2, torch.tensor(source_blocks, device=device)).clone()
    expected_scales = None if scales is None else scales.index_select(2, torch.tensor(source_blocks, device=device)).clone()
    expected_conv = state_pool.conv_states[:, source_slot].clone()
    expected_recurrent = state_pool.recurrent_states[:, source_slot].clone()

    # ModelRunner sets CUDA as the process default device.  Host checkpoint tensors must
    # still request CPU explicitly or pin_memory rejects a CUDA allocation.
    previous_default = torch.get_default_device()
    torch.set_default_device(device)
    try:
        manager = HybridSwapManager(
            payload,
            scales,
            state_pool,
            max_checkpoints=1,
            max_blocks_per_checkpoint=2,
            chunk_blocks=2,
            host_bytes=_manager_budget(payload, scales, state_pool, 1, 2, 2),
        )
    finally:
        torch.set_default_device(previous_default)
    manager.start_swap_out(source_seq, generation=1, block_ids=source_blocks)

    # The source is still mapped while D2H is in flight; it cannot be reserved again.
    assert state_pool.slot_for(source_seq) == source_slot
    with pytest.raises(RuntimeError, match="已拥有"):
        state_pool.reserve_slot(source_seq)
    interim_slot = state_pool.reserve_slot(interim_seq)
    state_pool.release_slot(interim_seq, interim_slot)

    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(source_seq, generation=1)
    manager.release_source(source_seq, generation=1)
    assert source_seq not in state_pool._sequence_to_slot

    destination_blocks = [1, 3]
    payload.zero_()
    if scales is not None:
        scales.zero_()
    # The test deliberately poisons destination pages on the compute stream.  Establish
    # the same safe boundary as scheduler allocation before the copy stream writes them.
    torch.cuda.synchronize(device)
    manager.start_restore(source_seq, generation=1, block_ids=destination_blocks)
    torch.cuda.synchronize(device)
    assert manager.poll_restore(source_seq, generation=1)
    manager.wait_for_restore(source_seq, generation=1)

    destination_slot = state_pool.slot_for(source_seq)
    assert destination_slot != source_slot
    assert torch.equal(_raw_bytes(payload.index_select(2, torch.tensor(destination_blocks, device=device))), _raw_bytes(expected_payload))
    if scales is not None:
        assert expected_scales is not None
        assert torch.equal(
            _raw_bytes(scales.index_select(2, torch.tensor(destination_blocks, device=device))), _raw_bytes(expected_scales)
        )
    assert torch.equal(_raw_bytes(state_pool.conv_states[:, destination_slot]), _raw_bytes(expected_conv))
    assert torch.equal(_raw_bytes(state_pool.recurrent_states[:, destination_slot]), _raw_bytes(expected_recurrent))

    manager.complete_restore(source_seq, generation=1)


@pytest.mark.gpu
def test_d2h_queue_failure_releases_source_slot_and_checkpoint_lease(monkeypatch, hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 2, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 201
    state_pool.reserve_slot(seq_id)
    manager = HybridSwapManager(
        payload, None, state_pool, 1, 1, 1, _manager_budget(payload, None, state_pool, 1, 1, 1)
    )

    def fail_index_select(*_args, **_kwargs):
        raise RuntimeError("injected D2H gather failure")

    monkeypatch.setattr(torch, "index_select", fail_index_select)
    record = manager.start_swap_out(seq_id, generation=1, block_ids=[0])
    assert record.phase.name == "FAILED"
    torch.cuda.synchronize(device)
    with pytest.raises(RuntimeError, match="D2H 失败"):
        manager.poll_swap_out(seq_id, generation=1)
    manager.discard_after_completion(seq_id, generation=1)

    assert manager.active_count == 0
    assert manager.leased_page_count == 0
    assert len(manager._free_pages) == manager.host_page_capacity
    assert seq_id not in state_pool._sequence_to_slot


@pytest.mark.gpu
def test_event_query_failure_enters_cleanup_ready_terminal_state(hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 2, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 203
    state_pool.reserve_slot(seq_id)
    manager = HybridSwapManager(
        payload, None, state_pool, 1, 1, 1, _manager_budget(payload, None, state_pool, 1, 1, 1)
    )
    record = manager.start_swap_out(seq_id, generation=1, block_ids=[0])
    torch.cuda.synchronize(device)

    class FailingEvent:
        def query(self):
            raise RuntimeError("injected async CUDA failure")

    record.event = FailingEvent()
    with pytest.raises(RuntimeError, match="D2H 失败"):
        manager.poll_swap_out(seq_id, generation=1)
    assert record.phase.name == "FAILED"
    assert record.cleanup_ready
    manager.discard_failed_after_completion(seq_id, generation=1)

    assert manager.active_count == 0
    assert seq_id not in state_pool._sequence_to_slot


@pytest.mark.gpu
def test_query_and_stream_sync_failure_quarantines_lease_and_source_slot(hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 2, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 204
    source_slot = state_pool.reserve_slot(seq_id)
    manager = HybridSwapManager(
        payload, None, state_pool, 1, 1, 1, _manager_budget(payload, None, state_pool, 1, 1, 1)
    )
    record = manager.start_swap_out(seq_id, generation=1, block_ids=[0])
    torch.cuda.synchronize(device)

    class FailingEvent:
        def query(self):
            raise RuntimeError("injected async CUDA failure")

    class FailingStream:
        def synchronize(self):
            raise RuntimeError("injected sticky CUDA failure")

    record.event = FailingEvent()
    manager.copy_stream = FailingStream()
    with pytest.raises(HybridTransferQuarantined, match="无法确认停止"):
        manager.poll_swap_out(seq_id, generation=1)

    assert manager.active_count == 1
    assert manager.leased_page_count == len(record.host_chunks) + len(record.gdn_pages)
    assert state_pool.slot_for(seq_id) == source_slot
    assert not record.cleanup_ready


@pytest.mark.gpu
def test_h2d_queue_failure_releases_destination_slot_and_checkpoint_lease(monkeypatch, hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 2, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 202
    state_pool.reserve_slot(seq_id)
    manager = HybridSwapManager(
        payload, None, state_pool, 1, 1, 1, _manager_budget(payload, None, state_pool, 1, 1, 1)
    )
    manager.start_swap_out(seq_id, generation=1, block_ids=[0])
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=1)
    manager.release_source(seq_id, generation=1)

    original_index_copy = torch.Tensor.index_copy_

    def fail_raw_scatter(tensor, dim, index, source):
        if tensor.device.type == "cuda" and tensor.dtype == torch.uint8:
            raise RuntimeError("injected H2D scatter failure")
        return original_index_copy(tensor, dim, index, source)

    monkeypatch.setattr(torch.Tensor, "index_copy_", fail_raw_scatter)
    record = manager.start_restore(seq_id, generation=1, block_ids=[1])
    assert record.phase.name == "FAILED"
    torch.cuda.synchronize(device)
    with pytest.raises(RuntimeError, match="H2D 失败"):
        manager.poll_restore(seq_id, generation=1)
    manager.discard_after_completion(seq_id, generation=1)

    assert manager.active_count == 0
    assert manager.leased_page_count == 0
    assert len(manager._free_pages) == manager.host_page_capacity
    assert seq_id not in state_pool._sequence_to_slot


@pytest.fixture
def qwen35_gdn_config():
    """真实 Qwen3.5-4B text-only 的 32 层交替布局：24 个 GDN + 8 个 full attention。"""
    return SimpleNamespace(
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        dtype=torch.bfloat16,
    )


def _make_manager(payload, scales, state_pool, max_checkpoints, max_blocks):
    """pin_memory 只接受 CPU 分配，构造期必须把默认 device 还原成 CPU。"""
    chunk_blocks = min(32, max_blocks)
    previous_default = torch.get_default_device()
    torch.set_default_device(torch.device("cpu"))
    try:
        return HybridSwapManager(
            payload,
            scales,
            state_pool,
            max_checkpoints,
            max_blocks,
            chunk_blocks,
            _manager_budget(
                payload, scales, state_pool, max_checkpoints, max_blocks, chunk_blocks
            ),
        )
    finally:
        torch.set_default_device(previous_default)


@pytest.mark.gpu
def test_full_24_layer_gdn_checkpoint_round_trips_bitwise(qwen35_gdn_config):
    """24 层 conv + FP32 recurrent 整体搬运；恢复到不同 slot 后逐字节相同。"""
    device = torch.device("cuda")
    payload = torch.zeros((2, 8, 4, 16, 4, 256), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(qwen35_gdn_config, capacity=2, device=device)
    seq_id, filler = 401, 402
    # 让 seq 拿到 slot 1：filler 先占住 slot 0，restore 才能落到另一个 slot。
    filler_slot = state_pool.reserve_slot(filler)
    source_slot = state_pool.reserve_slot(seq_id)
    assert (state_pool.conv_states.shape, state_pool.recurrent_states.shape) == (
        (24, 2, 8192, 4),
        (24, 2, 32, 128, 128),
    )
    torch.manual_seed(0)
    state_pool.conv_states[:, source_slot].copy_(
        torch.randn(state_pool.conv_states[:, source_slot].shape, dtype=torch.bfloat16, device=device)
    )
    state_pool.recurrent_states[:, source_slot].copy_(
        torch.randn(state_pool.recurrent_states[:, source_slot].shape, dtype=torch.float32, device=device)
    )
    payload.copy_(torch.randn(payload.shape, dtype=torch.bfloat16, device=device))
    expected_conv = state_pool.conv_states[:, source_slot].clone()
    expected_recurrent = state_pool.recurrent_states[:, source_slot].clone()
    source_blocks = [1, 2]
    expected_payload = payload.index_select(2, torch.tensor(source_blocks, device=device)).clone()

    manager = _make_manager(payload, None, state_pool, max_checkpoints=1, max_blocks=2)
    manager.start_swap_out(seq_id, generation=1, block_ids=source_blocks)
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=1)
    # 先归还 filler，再释放 source slot，restore 才会落到另一个物理 slot。
    state_pool.release_slot(filler, filler_slot)
    manager.release_source(seq_id, generation=1)

    payload.zero_()
    torch.cuda.synchronize(device)
    manager.start_restore(seq_id, generation=1, block_ids=[0, 3])
    torch.cuda.synchronize(device)
    assert manager.poll_restore(seq_id, generation=1)
    manager.wait_for_restore(seq_id, generation=1)
    destination_slot = state_pool.slot_for(seq_id)
    # spec §2.1 的每请求 GDN checkpoint 尺寸：1.5 MiB conv + 48 MiB FP32 recurrent。
    reported = manager.checkpoint_bytes(seq_id, generation=1)
    assert (reported["gdn_conv"], reported["gdn_recurrent"]) == (1_572_864, 50_331_648)
    assert reported["kv_scale"] == 0
    assert reported["gdn_conv"] + reported["gdn_recurrent"] == manager.gdn_checkpoint_bytes
    assert manager.gdn_pages_per_checkpoint * manager.host_page_bytes >= manager.gdn_checkpoint_bytes
    assert reported["total"] < manager.leased_host_bytes
    manager.complete_restore(seq_id, generation=1)

    assert destination_slot != source_slot
    assert torch.equal(
        _raw_bytes(payload.index_select(2, torch.tensor([0, 3], device=device))), _raw_bytes(expected_payload)
    )
    assert torch.equal(_raw_bytes(state_pool.conv_states[:, destination_slot]), _raw_bytes(expected_conv))
    assert torch.equal(_raw_bytes(state_pool.recurrent_states[:, destination_slot]), _raw_bytes(expected_recurrent))


@pytest.mark.gpu
def test_checkpoint_pool_and_block_capacity_are_bounded(hybrid_config):
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 4, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    first, second = 501, 502
    state_pool.reserve_slot(first)
    state_pool.reserve_slot(second)
    manager = _make_manager(payload, None, state_pool, max_checkpoints=1, max_blocks=2)

    with pytest.raises(RuntimeError, match="checkpoint 上限"):
        manager.start_swap_out(first, generation=1, block_ids=[0, 1, 2])
    with pytest.raises(ValueError, match="空 KV block table"):
        manager.start_swap_out(first, generation=1, block_ids=[])
    assert manager.active_count == 0

    manager.start_swap_out(first, generation=1, block_ids=[0])
    with pytest.raises(RuntimeError, match="已耗尽"):
        manager.start_swap_out(second, generation=1, block_ids=[1])
    with pytest.raises(RuntimeError, match="已有 checkpoint"):
        manager.start_swap_out(first, generation=1, block_ids=[0])
    assert manager.active_count == 1

    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(first, generation=1)
    manager.release_source(first, generation=1)
    manager.discard_after_completion(first, generation=1)
    assert manager.active_count == 0
    # lease 归还后容量恢复，容量本身不随使用次数增长。
    manager.start_swap_out(second, generation=1, block_ids=[1])
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(second, generation=1)


@pytest.mark.gpu
def test_concurrent_checkpoints_restore_out_of_order_without_cross_talk(hybrid_config):
    """两个在飞 checkpoint 乱序恢复，各自的 KV/GDN 内容不得互相污染。"""
    device = torch.device("cuda")
    block_size, num_blocks = 16, 4
    payload = torch.empty((2, 2, num_blocks, block_size, 2, 4), dtype=torch.bfloat16, device=device)
    torch.manual_seed(1)
    payload.copy_(torch.randn(payload.shape, dtype=torch.bfloat16, device=device))
    state_pool = HybridStatePool(hybrid_config, capacity=2, device=device)
    manager = _make_manager(payload, None, state_pool, max_checkpoints=2, max_blocks=1)

    sources = {601: 0, 602: 1}
    expected = {}
    for seq_id, block in sources.items():
        slot = state_pool.reserve_slot(seq_id)
        state_pool.conv_states[:, slot].fill_(seq_id)
        state_pool.recurrent_states[:, slot].fill_(float(seq_id))
        expected[seq_id] = (
            payload.index_select(2, torch.tensor([block], device=device)).clone(),
            state_pool.conv_states[:, slot].clone(),
            state_pool.recurrent_states[:, slot].clone(),
        )
        manager.start_swap_out(seq_id, generation=1, block_ids=[block])
    assert manager.active_count == 2

    torch.cuda.synchronize(device)
    # 完成顺序与发起顺序相反。
    for seq_id in (602, 601):
        assert manager.poll_swap_out(seq_id, generation=1)
        manager.release_source(seq_id, generation=1)
    payload.zero_()
    torch.cuda.synchronize(device)

    destinations = {602: 3, 601: 2}
    for seq_id, block in destinations.items():
        manager.start_restore(seq_id, generation=1, block_ids=[block])
    torch.cuda.synchronize(device)
    for seq_id in (601, 602):
        assert manager.poll_restore(seq_id, generation=1)
        manager.wait_for_restore(seq_id, generation=1)

    for seq_id, block in destinations.items():
        expected_payload, expected_conv, expected_recurrent = expected[seq_id]
        slot = state_pool.slot_for(seq_id)
        assert torch.equal(
            _raw_bytes(payload.index_select(2, torch.tensor([block], device=device))), _raw_bytes(expected_payload)
        )
        assert torch.equal(_raw_bytes(state_pool.conv_states[:, slot]), _raw_bytes(expected_conv))
        assert torch.equal(_raw_bytes(state_pool.recurrent_states[:, slot]), _raw_bytes(expected_recurrent))
        manager.complete_restore(seq_id, generation=1)
    assert manager.active_count == 0


@pytest.mark.gpu
def test_stale_generation_lookup_cannot_touch_the_next_checkpoint(hybrid_config):
    """H1：lease 归还后旧 generation 不再可寻址，晚到的 completion 只能报错。"""
    device = torch.device("cuda")
    payload = torch.zeros((2, 1, 2, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 701
    state_pool.reserve_slot(seq_id)
    manager = _make_manager(payload, None, state_pool, max_checkpoints=1, max_blocks=1)

    manager.start_swap_out(seq_id, generation=1, block_ids=[0])
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=1)
    manager.release_source(seq_id, generation=1)
    manager.start_restore(seq_id, generation=1, block_ids=[1])
    torch.cuda.synchronize(device)
    assert manager.poll_restore(seq_id, generation=1)
    first_slot = state_pool.slot_for(seq_id)
    manager.complete_restore(seq_id, generation=1)

    manager.start_swap_out(seq_id, generation=2, block_ids=[1])
    with pytest.raises(RuntimeError, match="generation=1"):
        manager.poll_swap_out(seq_id, generation=1)
    with pytest.raises(RuntimeError, match="generation=1"):
        manager.discard_after_completion(seq_id, generation=1)
    # 第二个 checkpoint 的 source slot 仍然完好绑定在该请求上。
    assert state_pool.slot_for(seq_id) == first_slot
    torch.cuda.synchronize(device)
    assert manager.poll_swap_out(seq_id, generation=2)


@pytest.mark.gpu
def test_repeated_cycles_allocate_nothing_and_teardown_returns_memory(hybrid_config):
    """资源上界：热路径不再分配显存；engine exit 式 drain 后回到构造前基线。"""
    device = torch.device("cuda")
    # 先回收同一进程内其它用例的残留张量，否则基线会在循环中途自行下降。
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before_manager = torch.cuda.memory_allocated(device)
    payload = torch.zeros((2, 1, 4, 16, 1, 4), dtype=torch.bfloat16, device=device)
    state_pool = HybridStatePool(hybrid_config, capacity=1, device=device)
    seq_id = 801
    state_pool.reserve_slot(seq_id)
    manager = _make_manager(payload, None, state_pool, max_checkpoints=1, max_blocks=1)
    assert manager.payload_host.is_pinned() and manager.host_arena.is_pinned()
    assert manager.index_host.is_pinned()

    gc.collect()
    torch.cuda.synchronize(device)
    steady_state = torch.cuda.memory_allocated(device)
    for generation in range(1, 4):
        manager.start_swap_out(seq_id, generation, block_ids=[generation % 4])
        torch.cuda.synchronize(device)
        assert manager.poll_swap_out(seq_id, generation)
        manager.release_source(seq_id, generation)
        manager.start_restore(seq_id, generation, block_ids=[(generation + 1) % 4])
        torch.cuda.synchronize(device)
        assert manager.poll_restore(seq_id, generation)
        manager.wait_for_restore(seq_id, generation)
        manager.complete_restore(seq_id, generation)
        assert manager.active_count == 0
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == steady_state

    # engine exit：先让 copy stream 排空，再释放 pool；不残留任何 GPU 分配。
    torch.cuda.synchronize(device)
    del manager, state_pool, payload
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated(device) == before_manager
