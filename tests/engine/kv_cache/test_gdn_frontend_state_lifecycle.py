"""GDN decode frontend 的 persistent state 生命周期验证（计划 T5）。

这里测的不是单次 kernel 的数值，而是 state 在长程 decode、prefill 交接、检查点保存/恢复
与 slot 回收复用之后是否仍然自洽：切换 frontend 不得改变任何一份持久 state 的内容，也不得
让某条请求读到别人的历史。真实 4B 模型的质量对拍另在 `_optional_model` 组，缺模型时跳过，
不把 skip 记成通过。
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from myvllm.engine.hybrid_state import (
    HybridStateCheckpointPool,
    HybridStatePool,
    bind_hybrid_state_to_modules,
)
from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet
from myvllm.utils.context import reset_context, set_context

pytestmark = pytest.mark.gpu

CAPACITY = 16
BACKENDS = ("unfused", "cuda")
MODEL_ROOT = Path(os.path.expanduser("~/huggingface"))


def _text_config():
    return SimpleNamespace(
        hidden_size=64,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
        rms_norm_eps=1e-6,
        dtype=torch.bfloat16,
    )


@pytest.fixture(scope="module", autouse=True)
def _process_group():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://localhost:29633", world_size=1, rank=0)
    yield


@pytest.fixture
def layer_and_pool():
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(20260909)
        config = _text_config()
        module = Qwen3_5GatedDeltaNet(config).cuda().to(torch.bfloat16)
        for parameter in module.parameters():
            parameter.requires_grad_(False)
            if parameter.dtype.is_floating_point:
                parameter.data.normal_(0, 0.05)
        module.A_log.data = torch.randn(config.linear_num_value_heads, device="cuda", dtype=torch.float32)
        module.dt_bias.data = torch.ones(config.linear_num_value_heads, device="cuda", dtype=torch.float32)
        pool = HybridStatePool(config, CAPACITY, torch.device("cuda"))
        bind_hybrid_state_to_modules(module, pool)
        yield module, pool, config
    finally:
        torch.set_default_device(default_device)
        torch.set_default_dtype(default_dtype)


def _forward(module, hidden, slots, *, is_prefill, query_lengths):
    set_context(
        is_prefill,
        cu_seqlens_q=torch.tensor(
            [0, *torch.tensor(query_lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
        ),
        query_lengths=tuple(query_lengths),
        state_slots=slots,
    )
    try:
        return module(hidden)
    finally:
        reset_context()


def _decode(module, hidden, slots):
    return _forward(module, hidden, slots, is_prefill=False, query_lengths=(1,) * hidden.shape[0])


def _zero_pool(pool):
    pool.conv_states.zero_()
    pool.recurrent_states.zero_()


# 固定的 slot 调度：批大小在 4/2/3 之间变化，slot 顺序每步重排，并让上一批用过的 slot
# 在后续步骤重新出现——padding 与复用交界正是最容易写串的地方。
_SLOT_SCHEDULE = (
    [3, 9, 1, 14],
    [14, 1, 9, 3],
    [7, 2],
    [11, 4, 0],
    [0, 4, 11, 7],
)


def _rollout(module, pool, config, backend, steps):
    """在给定 backend 上跑固定的 teacher-forced rollout，返回每步输出。"""
    module.decode_frontend_backend = backend
    _zero_pool(pool)
    outputs = []
    for step in range(steps):
        slot_list = _SLOT_SCHEDULE[step % len(_SLOT_SCHEDULE)]
        torch.manual_seed(770_000 + step)
        hidden = torch.randn(len(slot_list), config.hidden_size, device="cuda", dtype=torch.bfloat16)
        slots = torch.tensor(slot_list, dtype=torch.int64, device="cuda")
        outputs.append(_decode(module, hidden, slots).clone())
    return outputs


@pytest.mark.slow
def test_256_decode_steps_stay_identical_across_frontends(layer_and_pool):
    """长程 rollout：误差不能随步数累积，也不能因 batch/slot 重排而漂移。"""
    module, pool, config = layer_and_pool
    steps = 256

    unfused_outputs = _rollout(module, pool, config, "unfused", steps)
    unfused_conv = pool.conv_states.clone()
    unfused_recurrent = pool.recurrent_states.clone()

    cuda_outputs = _rollout(module, pool, config, "cuda", steps)

    worst = 0.0
    for step, (fused, reference) in enumerate(zip(cuda_outputs, unfused_outputs, strict=True)):
        error = float((fused.float() - reference.float()).abs().max())
        worst = max(worst, error)
        assert error == 0.0, f"第 {step} 步输出偏离 {error}（此前最大 {worst}）"
    assert torch.equal(pool.conv_states, unfused_conv)
    assert torch.equal(pool.recurrent_states, unfused_recurrent)


@pytest.mark.parametrize("prefill_lengths", [(5,), (3, 7), (1, 4)])
def test_prefill_then_decode_keeps_both_frontends_in_lockstep(layer_and_pool, prefill_lengths):
    """fresh prefill 与 chunked prefill 都走原路径，交接给 decode 后两条 frontend 仍一致。"""
    module, pool, config = layer_and_pool
    slots = torch.arange(len(prefill_lengths), dtype=torch.int64, device="cuda")
    torch.manual_seed(4242)
    prefill_hidden = torch.randn(sum(prefill_lengths), config.hidden_size, device="cuda", dtype=torch.bfloat16)
    decode_hidden = torch.randn(len(prefill_lengths), config.hidden_size, device="cuda", dtype=torch.bfloat16)

    results = {}
    for backend in BACKENDS:
        module.decode_frontend_backend = backend
        _zero_pool(pool)
        _forward(module, prefill_hidden, slots, is_prefill=True, query_lengths=prefill_lengths)
        prefill_conv = pool.conv_states.clone()
        output = _decode(module, decode_hidden, slots).clone()
        results[backend] = (prefill_conv, output, pool.conv_states.clone(), pool.recurrent_states.clone())

    # prefill 本身两边必须完全相同——它压根没有分流。
    assert torch.equal(results["unfused"][0], results["cuda"][0])
    for index in (1, 2, 3):
        assert torch.equal(results["unfused"][index], results["cuda"][index]), f"第 {index} 项不一致"


def test_checkpoint_restore_then_decode_matches_uninterrupted_run(layer_and_pool):
    """GPU 前缀检查点：恢复拷贝逐位一致，且恢复后继续用新 frontend 结果不变。

    两个判定分开：`save_from`/`load_into` 是纯拷贝，必须逐位一致；恢复之后的续算按数值
    契约与不停机执行比较。把二者混成一句"恢复无损"会掩盖其中任何一侧的偏差。
    """
    module, pool, config = layer_and_pool
    checkpoints = HybridStateCheckpointPool(config, 4, torch.device("cuda"))
    torch.manual_seed(5150)
    prefill_hidden = torch.randn(6, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    decode_hidden = torch.randn(1, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    outputs = {}
    for backend in BACKENDS:
        module.decode_frontend_backend = backend
        _zero_pool(pool)
        pool._sequence_to_slot.clear()
        pool._free_slots.clear()
        pool._free_slots.extend(range(CAPACITY))

        source_slot = pool.reserve_slot(1)
        source = torch.tensor([source_slot], dtype=torch.int64, device="cuda")
        _forward(module, prefill_hidden, source, is_prefill=True, query_lengths=(6,))

        # 不停机：直接在原 slot 上继续 decode。
        straight_conv = pool.conv_states.clone()
        straight_recurrent = pool.recurrent_states.clone()
        straight_output = _decode(module, decode_hidden, source).clone()

        # 恢复：存检查点 → 换一个新 slot 载入 → 在新 slot 上继续同一步 decode。
        pool.conv_states.copy_(straight_conv)
        pool.recurrent_states.copy_(straight_recurrent)
        checkpoints.save_from(pool, 1, 2)
        target_slot = pool.reserve_slot(2)
        checkpoints.load_into(pool, 2, 2)
        assert torch.equal(pool.conv_states[:, target_slot], straight_conv[:, source_slot])
        assert torch.equal(pool.recurrent_states[:, target_slot], straight_recurrent[:, source_slot])

        target = torch.tensor([target_slot], dtype=torch.int64, device="cuda")
        restored_output = _decode(module, decode_hidden, target).clone()
        assert torch.equal(restored_output, straight_output), f"{backend}: 恢复后续算与不停机不一致"
        outputs[backend] = (straight_output, restored_output)

    assert torch.equal(outputs["unfused"][0], outputs["cuda"][0])
    assert torch.equal(outputs["unfused"][1], outputs["cuda"][1])


def test_released_slot_is_zeroed_before_a_new_request_sees_it(layer_and_pool):
    """finish/abort 之后 slot 回到 free 列表；下一个请求必须从零 state 起算。"""
    module, pool, config = layer_and_pool
    module.decode_frontend_backend = "cuda"
    _zero_pool(pool)
    pool._sequence_to_slot.clear()
    pool._free_slots.clear()
    pool._free_slots.extend(range(CAPACITY))

    torch.manual_seed(6060)
    hidden = torch.randn(1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slot = pool.reserve_slot(1)
    slots = torch.tensor([slot], dtype=torch.int64, device="cuda")
    first = _decode(module, hidden, slots).clone()
    assert float(pool.conv_states[:, slot].abs().max()) > 0

    # free list 是 FIFO：释放的槽位排到队尾。先占满其余槽位，下一次分配才必然拿到它。
    for filler in range(2, CAPACITY + 1):
        pool.reserve_slot(filler)
    pool.release_slot(1, slot)
    reused = pool.reserve_slot(CAPACITY + 1)
    assert reused == slot, "本用例要求复用同一个物理槽位"
    assert float(pool.conv_states[:, slot].abs().max()) == 0.0
    assert float(pool.recurrent_states[:, slot].abs().max()) == 0.0

    second = _decode(module, hidden, slots).clone()

    assert torch.equal(second, first), "复用槽位后同样输入应给出同样的首步输出"


def test_untouched_slots_stay_bitwise_constant_across_a_rollout(layer_and_pool):
    """未参与的槽位在整段 rollout 里必须逐位不变，包括从未被任何批次引用的哨兵。"""
    module, pool, config = layer_and_pool
    module.decode_frontend_backend = "cuda"
    _zero_pool(pool)
    torch.manual_seed(7070)
    pool.conv_states.normal_(0, 0.3)
    pool.recurrent_states.normal_(0, 0.3)
    sentinel_conv = pool.conv_states.clone()
    sentinel_recurrent = pool.recurrent_states.clone()

    touched = set()
    for step in range(20):
        slot_list = _SLOT_SCHEDULE[step % len(_SLOT_SCHEDULE)]
        touched.update(slot_list)
        torch.manual_seed(8080 + step)
        hidden = torch.randn(len(slot_list), config.hidden_size, device="cuda", dtype=torch.bfloat16)
        _decode(module, hidden, torch.tensor(slot_list, dtype=torch.int64, device="cuda"))

    untouched = sorted(set(range(CAPACITY)) - touched)
    assert untouched, "调度表必须留下未参与的槽位，否则这条断言测不到东西"
    assert torch.equal(pool.conv_states[:, untouched], sentinel_conv[:, untouched])
    assert torch.equal(pool.recurrent_states[:, untouched], sentinel_recurrent[:, untouched])
