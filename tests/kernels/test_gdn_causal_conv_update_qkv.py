"""GDN decode frontend CUDA producer 的正确性、契约与执行路径门禁（计划 T3）。

oracle 是 `tests/helpers/gdn_frontend_oracle.py` 的独立公式，既不导入本 extension，也不复用
它的归约或布局。门限沿用 T0 冻结的那一套（BF16 网格步 ≤ 1、相对 L2 ≤ 1e-3、conv state 逐位
一致），不随 kernel 实现调整。
"""

import os
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from operators.gdn.cuda import causal_conv_update_qkv
from tests.helpers.gdn_frontend_oracle import (
    QWEN35_4B_GEOMETRY,
    GdnFrontendGeometry,
    bf16_grid_steps,
    causal_conv_update_qkv_ref,
    conv_accumulator_ref,
)

pytestmark = pytest.mark.gpu

GRID_STEP_TOL = 1
RELATIVE_L2_TOL = 1e-3
KERNEL_WIDTH = 4
SMALL_GEOMETRY = GdnFrontendGeometry(num_key_heads=1, num_value_heads=2, key_head_dim=128, value_head_dim=128)


def _case(batch, geometry=QWEN35_4B_GEOMETRY, *, capacity=64, seed=0, device="cuda"):
    torch.manual_seed(seed)
    projected = torch.randn(batch, geometry.conv_dim, device=device, dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.bfloat16)
    weight = (
        torch.randn(geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.float32) * 0.5
    ).bfloat16()
    slots = torch.randperm(capacity, device=device)[:batch].to(torch.int64)
    return projected, conv_state, weight, slots


def _flatten(query, key, value):
    batch = query.shape[1]
    return torch.cat(
        (query.reshape(batch, -1), key.reshape(batch, -1), value.reshape(batch, -1)), dim=-1
    )


def _call(projected, conv_state, weight, slots, geometry):
    return causal_conv_update_qkv(
        projected,
        conv_state,
        weight,
        slots,
        num_key_heads=geometry.num_key_heads,
        head_dim=geometry.key_head_dim,
    )


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 7, 8, 16, 32, 64])
def test_matches_independent_oracle_with_shuffled_slots(batch):
    """输出、写回 state 与未参与 slot 三者一起判定；只比输出会漏掉写坏别的槽位。"""
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, weight, slots = _case(batch, seed=900 + batch)
    reference_state = conv_state.clone()

    query, key, value = _call(projected, conv_state, weight, slots, geometry)
    expected_q, expected_k, expected_v, next_state = causal_conv_update_qkv_ref(
        projected, reference_state, weight, slots, geometry
    )

    actual = _flatten(query, key, value)
    expected = _flatten(expected_q, expected_k, expected_v)
    steps = int(bf16_grid_steps(actual, expected).max())
    assert steps <= GRID_STEP_TOL, f"输出偏离 oracle {steps} 格"
    relative_l2 = float((actual.float() - expected.float()).norm() / expected.float().norm())
    assert relative_l2 <= RELATIVE_L2_TOL

    expected_pool = reference_state.clone()
    expected_pool.index_copy_(0, slots, next_state)
    assert torch.equal(conv_state, expected_pool), "conv state 与 oracle 不逐位一致"

    untouched = torch.ones(conv_state.shape[0], dtype=torch.bool, device=conv_state.device)
    untouched[slots] = False
    assert torch.equal(conv_state[untouched], reference_state[untouched]), "未参与 slot 被改写"

    assert query.shape == (1, batch, geometry.num_key_heads, geometry.key_head_dim)
    assert value.shape == (1, batch, geometry.num_value_heads, geometry.value_head_dim)
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    for output in (query, key, value):
        assert output.data_ptr() not in {
            projected.data_ptr(), conv_state.data_ptr(), weight.data_ptr(), slots.data_ptr()
        }


def test_small_geometry_matches_oracle():
    """head 几何是显式参数而不是 kernel 里的隐藏常量。"""
    geometry = SMALL_GEOMETRY
    projected, conv_state, weight, slots = _case(3, geometry, capacity=8, seed=17)
    reference_state = conv_state.clone()

    query, key, value = _call(projected, conv_state, weight, slots, geometry)
    expected_q, expected_k, expected_v, _ = causal_conv_update_qkv_ref(
        projected, reference_state, weight, slots, geometry
    )

    assert query.shape == (1, 3, 1, 128) and value.shape == (1, 3, 2, 128)
    assert int(bf16_grid_steps(_flatten(query, key, value), _flatten(expected_q, expected_k, expected_v)).max()) <= GRID_STEP_TOL


_LAUNCH_COUNT_SCRIPT = textwrap.dedent(
    """
    import json
    import torch
    import torch.autograd
    from torch.profiler import ProfilerActivity, profile
    from operators.gdn.cuda import causal_conv_update_qkv

    torch.manual_seed(3)
    capacity, conv_dim = 64, 8192
    projected = torch.randn({batch}, conv_dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, conv_dim, 4, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(capacity, device="cuda")[:{batch}].to(torch.int64)

    # 预热用固定 batch 4：把编译、一次性 launch 配置检查与 handle 解析挪到计时窗口之外。
    warm_slots = torch.arange(4, dtype=torch.int64, device="cuda")
    causal_conv_update_qkv(torch.randn(4, conv_dim, device="cuda", dtype=torch.bfloat16),
                           conv_state, weight, warm_slots)
    torch.cuda.synchronize()
    before = conv_state.clone()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        query, key, value = causal_conv_update_qkv(projected, conv_state, weight, slots)
    torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print("LAUNCHES " + json.dumps({{
        "names": names,
        "query_shape": list(query.shape),
        "value_shape": list(value.shape),
        "state_unchanged": bool(torch.equal(conv_state, before)),
    }}))
    """
)


def _count_launches(batch: int) -> dict:
    """在独立进程里数一次 launch。

    profiler 的事件表在同一进程里跑过多轮之后会返回空表（`torch.profiler` 只保留当前
    cycle 的事件），此时「0 次 launch」与「真的没 launch」无法区分，断言就会变成噪声。
    换成子进程后每次都是干净的 profiler 状态，结论确定。
    """
    completed = subprocess.run(
        [sys.executable, "-c", _LAUNCH_COUNT_SCRIPT.format(batch=batch)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    for line in completed.stdout.splitlines():
        if line.startswith("LAUNCHES "):
            return json.loads(line[len("LAUNCHES ") :])
    raise AssertionError(f"worker 未产出计数：\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")


@pytest.mark.slow
def test_empty_batch_never_launches_and_leaves_state_untouched():
    geometry = QWEN35_4B_GEOMETRY

    report = _count_launches(0)

    assert report["names"] == [], f"空 batch 不应 launch 任何 kernel，实际 {report['names']}"
    assert report["query_shape"] == [1, 0, geometry.num_key_heads, geometry.key_head_dim]
    assert report["value_shape"] == [1, 0, geometry.num_value_heads, geometry.value_head_dim]
    assert report["state_unchanged"]


@pytest.mark.slow
def test_non_empty_batch_is_a_single_compute_launch():
    """§6.3 门槛 1：非空 frontend 必须是 1 次计算 launch，没有后续 QKV 拷贝。"""
    report = _count_launches(8)

    assert len(report["names"]) == 1, f"预期 1 次 launch，实际 {report['names']}"
    assert "causal_conv_update_qkv_kernel" in report["names"][0]
    assert not report["state_unchanged"], "非空 batch 必须真的写回 state"


def test_runs_on_the_callers_current_stream():
    """必须用调用方的当前 stream；落到默认 stream 会破坏 graph capture 与重叠。"""
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, weight, slots = _case(4, seed=7)
    reference_state = conv_state.clone()
    expected_q, expected_k, expected_v, _ = causal_conv_update_qkv_ref(
        projected, reference_state, weight, slots, geometry
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        query, key, value = _call(projected, conv_state, weight, slots, geometry)
    # 只同步该 stream：若 kernel 跑在默认 stream 上，这里读到的就不是完成后的结果。
    stream.synchronize()

    assert torch.equal(_flatten(query, key, value), _flatten(expected_q, expected_k, expected_v))


def test_cuda_graph_replay_follows_new_inputs_and_slots():
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, weight, slots = _case(4, seed=11)
    _call(projected, conv_state, weight, slots, geometry)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        query, key, value = _call(projected, conv_state, weight, slots, geometry)
    torch.cuda.synchronize()

    for step, new_slots in enumerate(([9, 2, 40, 17], [17, 40, 2, 9], [63, 0, 31, 5])):
        torch.manual_seed(2200 + step)
        projected.normal_()
        slots.copy_(torch.tensor(new_slots, dtype=torch.int64, device="cuda"))
        reference_state = conv_state.clone()
        expected_q, expected_k, expected_v, next_state = causal_conv_update_qkv_ref(
            projected, reference_state, weight, slots, geometry
        )
        expected_pool = reference_state.clone()
        expected_pool.index_copy_(0, slots, next_state)

        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(
            _flatten(query, key, value), _flatten(expected_q, expected_k, expected_v)
        ), f"step {step} 输出与 oracle 不一致"
        assert torch.equal(conv_state, expected_pool), f"step {step} conv state 与 oracle 不一致"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda p, s, w, l: (p.float(), s, w, l), "bfloat16"),
        (lambda p, s, w, l: (p.half(), s.half(), w.half(), l), "bfloat16"),
        (lambda p, s, w, l: (p, s, w, l.to(torch.int32)), "int64"),
        (lambda p, s, w, l: (p, s[:, :, :3].contiguous(), w[:, :3].contiguous(), l), "kernel width"),
        (lambda p, s, w, l: (p, s, w, l[:1]), "one slot per sequence"),
        (lambda p, s, w, l: (p[:, :-128].contiguous(), s, w, l), "channel counts disagree"),
        (None, "contiguous"),
        (lambda p, s, w, l: (p, s, w, l.cpu()), "CUDA"),
        (lambda p, s, w, l: (p.unsqueeze(0), s, w, l), "shape \\[B, C\\]"),
    ],
)
def test_rejects_invalid_contracts(mutate, message):
    """契约不满足时显式报错，不静默改走别的实现或忽略非法输入。"""
    projected, conv_state, weight, slots = _case(4, seed=13)
    if mutate is None:
        # 非连续输入：宽张量的列切片 shape 合法，但行 stride 不等于 C。
        wide = torch.randn(4, 2 * conv_state.shape[1], device="cuda", dtype=torch.bfloat16)
        arguments = (wide[:, : conv_state.shape[1]], conv_state, weight, slots)
    else:
        arguments = mutate(projected, conv_state, weight, slots)

    with pytest.raises(RuntimeError, match=message):
        causal_conv_update_qkv(*arguments)


@pytest.mark.parametrize(
    "num_key_heads, head_dim, message",
    [
        (40, 128, "cannot be split"),  # 2*key_dim 已经吃光全部 channel
        (1, 100, "whole value heads"),  # 余下的 channel 装不成整数个 value head
        (1, 64, "multiple of the channel tile"),  # 区间边界不落在 CTA 边界上
    ],
)
def test_rejects_head_geometry_that_does_not_tile_channels(num_key_heads, head_dim, message):
    projected, conv_state, weight, slots = _case(2, seed=19)

    with pytest.raises(RuntimeError, match=message):
        causal_conv_update_qkv(
            projected, conv_state, weight, slots, num_key_heads=num_key_heads, head_dim=head_dim
        )


_OUT_OF_RANGE_SLOT_SCRIPT = textwrap.dedent(
    """
    import torch
    from operators.gdn.cuda import causal_conv_update_qkv

    capacity, conv_dim = 8, 8192
    projected = torch.zeros(1, conv_dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.zeros(capacity, conv_dim, 4, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(conv_dim, 4, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([{slot}], dtype=torch.int64, device="cuda")
    causal_conv_update_qkv(projected, conv_state, weight, slots)
    torch.cuda.synchronize()
    print("NO_ASSERT")
    """
)


@pytest.mark.slow
@pytest.mark.parametrize("slot", [-1, 8, 1 << 40])
def test_out_of_range_slot_trips_device_assertion(slot):
    """越界 slot 必须硬失败，而不是被当成可忽略的 padding 写进别人的 state。

    device assert 会让整个 CUDA context 进入 sticky error，因此必须在独立进程里跑；
    该断言依赖构建时的 `-UNDEBUG`，本用例同时是它没有被优化掉的证据。
    """
    completed = subprocess.run(
        [sys.executable, "-c", _OUT_OF_RANGE_SLOT_SCRIPT.format(slot=slot)],
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert completed.returncode != 0, completed.stdout
    assert "NO_ASSERT" not in completed.stdout
    combined = completed.stdout + completed.stderr
    assert "GDN state slot" in combined or "device-side assert" in combined, combined


_SANITIZER_SCRIPT = textwrap.dedent(
    """
    import torch
    from operators.gdn.cuda import causal_conv_update_qkv

    torch.manual_seed(0)
    capacity, conv_dim = 64, 8192
    for batch in (1, 3, 8, 33):
        projected = torch.randn(batch, conv_dim, device="cuda", dtype=torch.bfloat16)
        conv_state = torch.randn(capacity, conv_dim, 4, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16)
        slots = torch.randperm(capacity, device="cuda")[:batch].to(torch.int64)
        causal_conv_update_qkv(projected, conv_state, weight, slots)
    torch.cuda.synchronize()
    print("SANITIZER_OK")
    """
)


def _compute_sanitizer() -> str | None:
    """CUDA toolkit 常把 compute-sanitizer 装在自己的子目录里而不放进 PATH。"""
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/opt/cuda", "/usr/local/cuda"]
    for root in roots:
        if not root:
            continue
        candidate = Path(root) / "compute-sanitizer" / "compute-sanitizer"
        if candidate.is_file():
            return str(candidate)
    return None


@pytest.mark.slow
@pytest.mark.optional
@pytest.mark.skipif(_compute_sanitizer() is None, reason="需要 compute-sanitizer")
@pytest.mark.parametrize("tool", ["memcheck", "racecheck"])
def test_compute_sanitizer_reports_no_errors(tool):
    completed = subprocess.run(
        [_compute_sanitizer(), "--tool", tool, "--error-exitcode", "1", sys.executable, "-c", _SANITIZER_SCRIPT],
        capture_output=True,
        text=True,
        timeout=3600,
    )

    combined = completed.stdout + completed.stderr
    assert "SANITIZER_OK" in completed.stdout, combined
    assert completed.returncode == 0, combined
    assert "0 errors" in combined, combined


def _oracle_activated(projected, conv_state, weight, slots):
    """按冻结口径算出 ``[B, C]`` 的 frontend 输出，不依赖 head 几何。

    `causal_conv_update_qkv_ref` 需要一个 `GdnFrontendGeometry`（要求 value heads 是 key
    heads 的整数倍）；本 helper 只走「累加 → BF16 → SiLU → BF16」，因此能覆盖那些
    native 入口接受、但不满足 grouped-head 整除关系的 channel 划分。
    """
    convolved = conv_accumulator_ref(projected, conv_state, weight, slots).to(projected.dtype)
    return torch.nn.functional.silu(convolved.float()).to(projected.dtype)


def test_tail_block_geometry_is_covered():
    """conv_dim 不是 channel tile 整数倍时的尾块分支。

    wrapper 只要求 `key_dim % 128 == 0` 与 `value_dim % head_dim == 0`，所以
    ``conv_dim = 2*128 + 96 = 352`` 是合法输入且尾块非空（352 % 128 = 96）。
    """
    torch.manual_seed(4711)
    num_key_heads, head_dim, num_value_heads = 4, 32, 3
    conv_dim = 2 * num_key_heads * head_dim + num_value_heads * head_dim
    assert conv_dim % 128 != 0, "本用例必须落在尾块上，否则测不到那条分支"
    capacity = 8
    projected = torch.randn(3, conv_dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, conv_dim, KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(conv_dim, KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([5, 0, 3], dtype=torch.int64, device="cuda")
    reference_state = conv_state.clone()

    query, key, value = causal_conv_update_qkv(
        projected, conv_state, weight, slots, num_key_heads=num_key_heads, head_dim=head_dim
    )

    expected = _oracle_activated(projected, reference_state, weight, slots)
    actual = _flatten(query, key, value)
    assert actual.shape == expected.shape
    assert int(bf16_grid_steps(actual, expected).max()) <= GRID_STEP_TOL
    assert query.shape == (1, 3, num_key_heads, head_dim)
    assert value.shape == (1, 3, num_value_heads, head_dim)


@pytest.mark.parametrize("fill", [1e-38, 1e38, float("nan"), float("inf"), float("-inf")])
def test_kernel_nonfinite_classification_matches_oracle(fill):
    """冻结门限里的 NaN/Inf 那一行必须对 **kernel** 成立，而不只是对 oracle 与生产 conv 成立。

    kernel 的 SiLU 是手写的 `x * (1/(1+expf(-x)))`，与 `F.silu` 在 ±Inf / NaN 上的分类和
    符号一致性只能实测。
    """
    geometry = QWEN35_4B_GEOMETRY
    _, _, weight, _ = _case(1, seed=61)
    conv_state = torch.full((4, geometry.conv_dim, KERNEL_WIDTH), fill, device="cuda", dtype=torch.bfloat16)
    projected = torch.full((1, geometry.conv_dim), fill, device="cuda", dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int64, device="cuda")
    reference_state = conv_state.clone()

    query, key, value = _call(projected, conv_state, weight, slots, geometry)
    actual = _flatten(query, key, value)
    expected = _oracle_activated(projected, reference_state, weight, slots)

    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(torch.isinf(actual), torch.isinf(expected))
    assert torch.equal(
        torch.signbit(actual) & ~torch.isnan(actual), torch.signbit(expected) & ~torch.isnan(expected)
    )
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    if bool(finite.any()):
        assert int(bf16_grid_steps(actual, expected)[finite].max()) <= GRID_STEP_TOL


def test_contiguous_slot_pattern_matches_oracle():
    """冻结矩阵的 contiguous slot 档：正确性不能只在 shuffled 上验过。"""
    geometry = QWEN35_4B_GEOMETRY
    torch.manual_seed(83)
    capacity = 16
    projected = torch.randn(4, geometry.conv_dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, geometry.conv_dim, KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    weight = (torch.randn(geometry.conv_dim, KERNEL_WIDTH, device="cuda") * 0.5).bfloat16()
    slots = torch.arange(4, dtype=torch.int64, device="cuda")
    reference_state = conv_state.clone()

    query, key, value = _call(projected, conv_state, weight, slots, geometry)
    expected_q, expected_k, expected_v, next_state = causal_conv_update_qkv_ref(
        projected, reference_state, weight, slots, geometry
    )

    assert torch.equal(_flatten(query, key, value), _flatten(expected_q, expected_k, expected_v))
    expected_pool = reference_state.clone()
    expected_pool.index_copy_(0, slots, next_state)
    assert torch.equal(conv_state, expected_pool)


@pytest.mark.parametrize("target", ["conv_state", "weight"])
def test_rejects_non_contiguous_state_and_weight(target):
    projected, conv_state, weight, slots = _case(2, seed=97)
    wide_state = torch.randn(8, 2 * conv_state.shape[1], KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    wide_weight = torch.randn(2 * weight.shape[0], KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    arguments = (
        (projected, wide_state[:, : conv_state.shape[1]], weight, slots)
        if target == "conv_state"
        else (projected, conv_state, wide_weight[: weight.shape[0] * 2 : 2], slots)
    )

    with pytest.raises(RuntimeError, match="contiguous"):
        causal_conv_update_qkv(*arguments)


def test_rejects_conv_state_on_a_different_device():
    projected, conv_state, weight, slots = _case(2, seed=101)

    with pytest.raises(RuntimeError, match="CUDA"):
        causal_conv_update_qkv(projected, conv_state.cpu(), weight, slots)
