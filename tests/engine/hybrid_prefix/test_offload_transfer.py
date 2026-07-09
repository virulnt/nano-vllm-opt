"""V3-A P2：GDN 检查点的 host 传输原语（capture / restore）。

与 `hybrid_swap` 的传输**不是同一个问题**，所以不复用那个 manager：swap 读的是已经
被冻结的请求，源在整个 D2H 期间不会变；这里的 producer 在快照排队之后立刻继续前向，
下一步就会覆盖同一块 active state。因此本模块的核心不变式只有一条：

    快照必须先在 compute stream 上 D2D 到独立 staging，D2H 才允许异步进行。

`test_capture_survives_immediate_producer_mutation` 就是这条不变式的可证伪形式——
把它删掉，实现退化成「copy stream 直接读 active slot」也能让其余用例全绿。

byte oracle 一律用 `view(torch.uint8)` 逐字节比较，不比较数值：conv 是模型 dtype、
recurrent 是 FP32，载入后必须与「一路算过来」逐位一致，容差比较会放过真正的错误。
"""

from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.hybrid_prefix_offload import (
    HybridPrefixOffloadPool,
    HybridPrefixStagingBusy,
    HybridPrefixTransferQuarantined,
    TransferKind,
    TransferPhase,
)
from myvllm.engine.hybrid_state import HybridStatePool, hybrid_state_bytes


def make_hybrid_config(dtype=torch.bfloat16):
    return SimpleNamespace(
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        dtype=dtype,
    )


def raw_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(torch.uint8).cpu()


def fill_state(state_pool: HybridStatePool, slot: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """把一个 active slot 填成随机内容，返回它的独立副本作为 oracle。"""
    conv = state_pool.conv_states[:, slot]
    recurrent = state_pool.recurrent_states[:, slot]
    conv.copy_(torch.randn(conv.shape, dtype=torch.float32, device=conv.device, generator=generator))
    recurrent.copy_(torch.randn(recurrent.shape, dtype=torch.float32, device=recurrent.device, generator=generator))
    return conv.clone(), recurrent.clone()


def drain_transfer(pool: HybridPrefixOffloadPool, transfer) -> None:
    """把一次传输轮询到完成；实现有 bug 时由 pytest 的整体超时兜底。"""
    while not pool.poll(transfer):
        pass


@pytest.fixture
def gpu_pools(request):
    dtype = getattr(request, "param", torch.bfloat16)
    device = torch.device("cuda")
    hf_config = make_hybrid_config(dtype)
    state_pool = HybridStatePool(hf_config, capacity=3, device=device)
    pool = HybridPrefixOffloadPool(state_pool, hf_config, capacity=2, staging_slots=1)
    return hf_config, state_pool, pool


@pytest.mark.gpu
def test_pool_allocates_exactly_the_declared_geometry(gpu_pools):
    hf_config, _, pool = gpu_pools
    per_checkpoint = hybrid_state_bytes(hf_config, 1)

    assert pool.capacity == 2
    assert pool.staging_slots == 1
    assert pool.host_bytes == 2 * per_checkpoint
    assert pool.staging_bytes == 1 * per_checkpoint
    assert pool.conv_host.is_pinned() and pool.recurrent_host.is_pinned()
    assert pool.free_staging() == 1


@pytest.mark.gpu
@pytest.mark.parametrize("gpu_pools", [torch.bfloat16, torch.float16], indirect=True)
def test_capture_survives_immediate_producer_mutation(gpu_pools):
    """快照排队后 producer 立刻覆盖 active slot，host 副本仍必须是旧内容。

    这是本模块存在的全部理由。

    **必须先把 copy stream 占住。** 不占的话 D2H 通常抢在 producer 的改写之前跑完，
    「copy stream 直接读 active slot」的错误实现也会碰巧通过——实测确认过这一点。
    先在 copy stream 上排一段 spin kernel，D2H 就必然排到改写之后，两种实现的行为
    才真正分开：正确实现读的是已定格的 staging，错误实现读到的是被清零的 source。
    """
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(7)
    sequence_id = 11
    slot = state_pool.reserve_slot(sequence_id)
    expected_conv, expected_recurrent = fill_state(state_pool, slot, generator)

    with torch.cuda.stream(pool.copy_stream):
        # torch.cuda._sleep 是 PyTorch 自己的测试用 spin kernel，用来确定性地
        # 制造流间时序，而不是靠 sleep 撞运气。
        torch.cuda._sleep(400_000_000)
    transfer = pool.start_capture(0, sequence_id)
    # 下一步前向：同一个 compute stream 上立即整块改写 source。
    state_pool.conv_states[:, slot].fill_(0)
    state_pool.recurrent_states[:, slot].fill_(0)
    torch.cuda.current_stream().synchronize()
    drain_transfer(pool, transfer)

    assert torch.equal(raw_bytes(pool.conv_host[0]), raw_bytes(expected_conv))
    assert torch.equal(raw_bytes(pool.recurrent_host[0]), raw_bytes(expected_recurrent))


@pytest.mark.gpu
@pytest.mark.parametrize("gpu_pools", [torch.bfloat16, torch.float16], indirect=True)
def test_capture_restore_round_trip_is_byte_exact(gpu_pools):
    """恢复出来的 state 必须与快照那一刻逐字节相同，否则命中前缀的输出会与未命中不同。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(3)
    producer, consumer = 21, 22
    source_slot = state_pool.reserve_slot(producer)
    expected_conv, expected_recurrent = fill_state(state_pool, source_slot, generator)

    capture = pool.start_capture(1, producer)
    drain_transfer(pool, capture)
    pool.release(capture)
    # producer 结束、槽位被别的请求复用：host 副本与它再无关系。
    state_pool.release_slot(producer, source_slot)
    destination_slot = state_pool.reserve_slot(consumer)
    assert torch.equal(state_pool.conv_states[:, destination_slot], torch.zeros_like(expected_conv))

    restore = pool.start_restore(1, consumer)
    drain_transfer(pool, restore)
    pool.wait_on_compute(restore)
    pool.release(restore)

    assert torch.equal(raw_bytes(state_pool.conv_states[:, destination_slot]), raw_bytes(expected_conv))
    assert torch.equal(raw_bytes(state_pool.recurrent_states[:, destination_slot]), raw_bytes(expected_recurrent))


@pytest.mark.gpu
def test_multiple_consumers_share_one_immutable_host_entry(gpu_pools):
    """一份 host 检查点可以被多个请求各自恢复到自己的 active slot。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(5)
    producer = 31
    source_slot = state_pool.reserve_slot(producer)
    expected_conv, expected_recurrent = fill_state(state_pool, source_slot, generator)
    capture = pool.start_capture(0, producer)
    drain_transfer(pool, capture)
    pool.release(capture)
    state_pool.release_slot(producer, source_slot)

    for consumer in (32, 33):
        slot = state_pool.reserve_slot(consumer)
        restore = pool.start_restore(0, consumer)
        drain_transfer(pool, restore)
        pool.wait_on_compute(restore)
        pool.release(restore)
        assert torch.equal(raw_bytes(state_pool.conv_states[:, slot]), raw_bytes(expected_conv))
        assert torch.equal(raw_bytes(state_pool.recurrent_states[:, slot]), raw_bytes(expected_recurrent))
        state_pool.release_slot(consumer, slot)


@pytest.mark.gpu
def test_staging_is_leased_until_release_not_until_completion(gpu_pools):
    """D2H 完成只说明可以发布，staging 要等调用方交还才能给下一次传输。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(9)
    first, second = 41, 42
    state_pool.reserve_slot(first)
    fill_state(state_pool, state_pool.slot_for(first), generator)
    state_pool.reserve_slot(second)
    fill_state(state_pool, state_pool.slot_for(second), generator)

    transfer = pool.start_capture(0, first)
    assert pool.free_staging() == 0
    with pytest.raises(HybridPrefixStagingBusy):
        pool.start_capture(1, second)

    drain_transfer(pool, transfer)
    assert pool.free_staging() == 0, "完成不等于交还：staging 里还是这一份快照"
    pool.release(transfer)
    assert pool.free_staging() == 1
    reused = pool.start_capture(1, second)
    drain_transfer(pool, reused)
    pool.release(reused)


@pytest.mark.gpu
def test_release_before_completion_is_rejected(gpu_pools):
    """D2H 还在飞时归还 staging，下一次 capture 会当场写坏正在读的源。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(13)
    sequence_id = 51
    state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, state_pool.slot_for(sequence_id), generator)

    transfer = pool.start_capture(0, sequence_id)
    if transfer.phase is TransferPhase.RUNNING:
        with pytest.raises(RuntimeError, match="未完成"):
            pool.release(transfer)
    drain_transfer(pool, transfer)
    pool.release(transfer)


@pytest.mark.gpu
def test_transfer_carries_its_kind_and_endpoints(gpu_pools):
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(17)
    sequence_id = 61
    slot = state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, slot, generator)

    transfer = pool.start_capture(0, sequence_id)

    assert transfer.kind is TransferKind.CAPTURE
    assert transfer.host_slot == 0
    assert transfer.sequence_id == sequence_id
    assert transfer.state_slot == slot
    drain_transfer(pool, transfer)
    assert transfer.phase is TransferPhase.DONE
    pool.release(transfer)


@pytest.mark.gpu
def test_host_slot_bounds_and_slot_ownership_are_checked(gpu_pools):
    """越界 host 槽位与没有 active slot 的请求都必须显式报错，不能静默搬空数据。"""
    _, state_pool, pool = gpu_pools
    sequence_id = 71
    state_pool.reserve_slot(sequence_id)

    with pytest.raises(IndexError):
        pool.start_capture(pool.capacity, sequence_id)
    with pytest.raises(IndexError):
        pool.start_restore(-1, sequence_id)
    with pytest.raises(RuntimeError, match="没有已分配的 GDN state slot"):
        pool.start_capture(0, 999)


@pytest.mark.gpu
def test_double_release_is_rejected(gpu_pools):
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(19)
    sequence_id = 81
    state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, state_pool.slot_for(sequence_id), generator)

    transfer = pool.start_capture(0, sequence_id)
    drain_transfer(pool, transfer)
    pool.release(transfer)
    with pytest.raises(RuntimeError, match="已归还"):
        pool.release(transfer)


@pytest.mark.gpu
def test_drain_returns_every_staging_lease(gpu_pools):
    """engine exit / cache reset 必须能结束在飞的 capture，不能把 staging 漏掉。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(23)
    sequence_id = 91
    state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, state_pool.slot_for(sequence_id), generator)

    pool.start_capture(0, sequence_id)
    assert pool.free_staging() == 0

    pool.drain()

    assert pool.free_staging() == pool.staging_slots
    assert pool.in_flight() == 0


# --------------------------------------------------------------------------
# P5：错误注入与 KV 隔离
# --------------------------------------------------------------------------


@pytest.mark.gpu
def test_failed_transfer_raises_instead_of_reporting_not_done(gpu_pools):
    """设备错误必须显式抛出，且**绝不能报成功**。

    失败路径下 ``poll`` 会先确认拷贝真的停了才抛错，所以在此之前它返回 False。
    因此这里必须轮询而不是只调一次——单次调用的结果取决于 event 什么时候完成，
    写成一次调用就是个时序依赖的用例（P2 已经踩过一次同类问题）。
    """
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(29)
    sequence_id = 101
    state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, state_pool.slot_for(sequence_id), generator)
    transfer = pool.start_capture(0, sequence_id)
    # 注入一个设备错误：这里测的是失败后的状态机，不是真实 CUDA 故障本身。
    pool._mark_failed(transfer, RuntimeError("injected device failure"))

    with pytest.raises(RuntimeError, match="GDN 检查点传输失败"):
        while True:
            assert pool.poll(transfer) is False, "失败的传输不能被报成完成"

    assert transfer.phase is TransferPhase.FAILED
    # 确认拷贝已停之后才允许回收，回收后 staging 必须真的可用
    pool.release(transfer)
    assert pool.free_staging() == pool.staging_slots


@pytest.mark.gpu
def test_failed_transfer_is_not_recycled_before_the_copy_is_confirmed_stopped(gpu_pools):
    """没确认 DMA 停止就把 staging 放回池子，下一次传输会写坏正在被读的内存。"""
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(31)
    sequence_id = 111
    state_pool.reserve_slot(sequence_id)
    fill_state(state_pool, state_pool.slot_for(sequence_id), generator)
    transfer = pool.start_capture(0, sequence_id)
    pool._mark_failed(transfer, RuntimeError("injected device failure"))
    transfer.cleanup_ready = False

    with pytest.raises(HybridPrefixTransferQuarantined):
        pool.release(transfer)

    assert pool.free_staging() == 0, "隔离期间 staging 不得回到空闲池"


@pytest.mark.gpu
def test_transfers_never_touch_kv_payload_or_scale(gpu_pools):
    """GDN 检查点搬的只有 conv + recurrent。KV 一个字节都不参与，容量账才算得清。

    结构上本来就碰不到（pool 只持有 conv/recurrent 张量），这条用例把它钉成契约：
    将来谁往这个池子里塞 KV，哨兵会当场变。
    """
    _, state_pool, pool = gpu_pools
    generator = torch.Generator(device="cuda").manual_seed(37)
    device = torch.device("cuda")
    # 分页 KV 的 payload 与 FP32 scale 页，按 scale-only 契约成对存在
    payload = torch.full((2, 2, 4, 16, 2, 4), 7, dtype=torch.int8, device=device)
    scale = torch.full((2, 2, 4, 16, 2), 3.5, dtype=torch.float32, device=device)
    payload_before, scale_before = raw_bytes(payload), raw_bytes(scale)

    producer, consumer = 121, 122
    source_slot = state_pool.reserve_slot(producer)
    expected_conv, _ = fill_state(state_pool, source_slot, generator)
    capture = pool.start_capture(0, producer)
    drain_transfer(pool, capture)
    pool.release(capture)
    state_pool.release_slot(producer, source_slot)
    destination_slot = state_pool.reserve_slot(consumer)
    restore = pool.start_restore(0, consumer)
    drain_transfer(pool, restore)
    pool.wait_on_compute(restore)
    pool.release(restore)

    assert torch.equal(raw_bytes(payload), payload_before), "KV payload 被传输路径改动"
    assert torch.equal(raw_bytes(scale), scale_before), "KV scale 页被传输路径改动"
    assert torch.equal(raw_bytes(state_pool.conv_states[:, destination_slot]), raw_bytes(expected_conv))
    # 池子里只有 GDN：host 字节数恰好是 capacity 份检查点，装不下任何 KV
    assert pool.host_bytes == pool.capacity * (
        pool.conv_host[0].numel() * pool.conv_host.element_size()
        + pool.recurrent_host[0].numel() * pool.recurrent_host.element_size()
    )
