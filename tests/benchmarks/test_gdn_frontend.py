"""GDN decode frontend 四臂对照的 pytest 入口（计划 §6、§7.3）。

三层用途分开：契约用例不需要 GPU；数值门禁在 GPU 上把每条臂对独立 oracle 对拍；
`gpu and slow` 的 sweep 才真正采集性能并按 `protocol.write_result_document` 落盘。
正确性与延迟不在同一次运行里混算。
"""

import os
from pathlib import Path

import pytest
import torch

import contextlib

import torch.distributed as dist

from tests.benchmarks.gdn_frontend import (
    FRONTEND_ARMS,
    GDN_LAYERS,
    arm_callable,
    build_layer_workload,
    build_workload,
    compare_arm_to_oracle,
    measure_arm,
    measure_arm_cuda_graph,
    measure_layer,
    run_e2e_cell_in_subprocess,
)
from tests.benchmarks.protocol import write_result_document

# 与 `tests/kernels/test_gdn_frontend_oracle.py` 同一套冻结门限（计划 T0）。
GRID_STEP_TOL = 1
RELATIVE_L2_TOL = 1e-3

# §6.2 的冻结矩阵。`c_cuda` 在 T3 落地前不参与，缺席由 `_available_arms` 显式记录；
# B=0（不 launch、不写 state）是 native 入口的契约，由 T3 的 kernel 用例覆盖，
# A0/A1/B 这三条 PyTorch 臂本来就不接受空批。
PERFORMANCE_BATCHES = (1, 2, 4, 8, 16, 32, 64)
SLOT_PATTERNS = ("contiguous", "shuffled")
SWEEP_WARMUP = 20
SWEEP_REPEATS = 200
RESULT_DIR = Path("data/gdn-decode-frontend")


def test_frontend_arm_registry_is_closed():
    assert FRONTEND_ARMS == ("a0_current", "a1_grouped", "b_fla_conv", "c_cuda")
    with pytest.raises(ValueError, match="未知 frontend 臂"):
        arm_callable("b_fla_conv_fast")


def test_geometry_matches_qwen35_4b():
    from tests.helpers.gdn_frontend_oracle import QWEN35_4B_GEOMETRY as geometry

    assert (geometry.key_dim, geometry.value_dim, geometry.conv_dim) == (2048, 4096, 8192)
    assert geometry.repeats == 2


@pytest.mark.gpu
def test_build_workload_rejects_unusable_configuration():
    with pytest.raises(ValueError, match="capacity"):
        build_workload(8, capacity=4, layers=1)
    with pytest.raises(ValueError, match="slot_pattern"):
        build_workload(2, layers=1, slot_pattern="sorted")


@pytest.mark.gpu
def test_shuffled_workload_uses_distinct_non_contiguous_slots():
    """强 baseline 不能建立在连续 slot 上：真实调度里 slot 由分配顺序决定。"""
    workload = build_workload(8, capacity=64, layers=1, slot_pattern="shuffled")
    slots = workload.state_slots.tolist()

    assert len(set(slots)) == len(slots)
    assert slots != sorted(slots) or max(slots) >= 8


def _available_arms():
    """T3 之前 `c_cuda` 不存在；缺席要显式跳过，不能悄悄按三臂通过。"""
    arms = ["a0_current", "a1_grouped", "b_fla_conv"]
    try:
        from operators.gdn.cuda import causal_conv_update_qkv  # noqa: F401
    except (ImportError, AttributeError):
        return arms, False
    return [*arms, "c_cuda"], True


ARMS_UNDER_TEST, CUDA_ARM_PRESENT = _available_arms()


@pytest.mark.gpu
@pytest.mark.parametrize("arm", ARMS_UNDER_TEST)
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 7, 8, 16, 32])
def test_arm_matches_independent_oracle(arm, batch):
    """每条参与比较的臂都必须通过同一套数值门限，包括强 baseline。

    强 baseline 若靠改数学（例如让 FLA 自带的 SiLU 吃掉一次中间舍入）变快，比出来的
    就不是同一个函数，速度对照也失去意义。
    """
    workload = build_workload(batch, capacity=64, layers=1, slot_pattern="shuffled", seed=700 + batch)

    report = compare_arm_to_oracle(arm, workload)

    assert report["max_grid_steps"] <= GRID_STEP_TOL, report
    assert report["relative_l2"] <= RELATIVE_L2_TOL, report
    assert report["conv_state_bitwise_equal"], report
    if arm != "a0_current":
        # A0 交出 H=32 的重复表示，本来就多一份拷贝；A1/B/C 必须直接给出连续 grouped QKV。
        # 这条对 A1/B 是同义反复——它们和 oracle 共用 `split_grouped_qkv`（那里就有
        # `.contiguous()`）。真正被它门禁的是 C：C 走 native 入口，layout 由 kernel 决定。
        assert report["query_contiguous"] and report["key_contiguous"] and report["value_contiguous"]


@pytest.mark.gpu
@pytest.mark.parametrize("arm", ARMS_UNDER_TEST)
def test_arm_leaves_unused_slots_bitwise_untouched(arm):
    workload = build_workload(4, capacity=32, layers=1, slot_pattern="shuffled")
    snapshot = workload.snapshot()
    slots = workload.state_slots.tolist()

    arm_callable(arm)(
        workload.projected, workload.conv_pools[0], workload.weight, workload.state_slots, workload.geometry
    )

    untouched = [slot for slot in range(32) if slot not in slots]
    assert torch.equal(workload.conv_pools[0][untouched], snapshot[0][untouched])


@pytest.mark.gpu
@pytest.mark.slow
def test_frontend_arm_sweep_writes_result_document():
    """冻结矩阵上采集 A0/A1/B（以及 T3 之后的 C）的 eager 与精确 batch graph 延迟。

    结果落 `data/gdn-decode-frontend/`；`NANO_VLLM_GDN_FRONTEND_RESULT_DIR` 可改写
    目标目录，便于在不污染仓库产物目录的前提下试跑。
    """
    arms, has_cuda_arm = ARMS_UNDER_TEST, CUDA_ARM_PRESENT
    result_dir = Path(os.environ.get("NANO_VLLM_GDN_FRONTEND_RESULT_DIR", RESULT_DIR))
    result_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for slot_pattern in SLOT_PATTERNS:
        for batch in PERFORMANCE_BATCHES:
            workload = build_workload(batch, slot_pattern=slot_pattern)
            row = {"batch": batch, "slot_pattern": slot_pattern}
            for arm in arms:
                eager = measure_arm(arm, workload, warmup=SWEEP_WARMUP, repeats=SWEEP_REPEATS)
                graph = measure_arm_cuda_graph(arm, workload, warmup=SWEEP_WARMUP, repeats=SWEEP_REPEATS)
                row[arm] = {
                    "eager_median_us": eager.median_us,
                    "eager_p90_us": eager.p90_us,
                    "graph_median_us": graph.median_us,
                    "graph_p90_us": graph.p90_us,
                    "samples": len(eager.samples_us),
                }
            rows.append(row)
            del workload
            torch.cuda.empty_cache()

    config = {
        "benchmark": "gdn-decode-frontend",
        "arms": arms,
        "cuda_arm_present": has_cuda_arm,
        "batches": list(PERFORMANCE_BATCHES),
        "slot_patterns": list(SLOT_PATTERNS),
        "layers_per_sample": GDN_LAYERS,
        "geometry": "qwen3.5-4b/bf16/tp1",
        "execution": ["eager", "exact_batch_cuda_graph"],
        "grid_step_tolerance": GRID_STEP_TOL,
        "relative_l2_tolerance": RELATIVE_L2_TOL,
        "seed": 20260909,
        "defaults": {"warmup": SWEEP_WARMUP, "repeats": SWEEP_REPEATS},
    }
    result_path, manifest_path = write_result_document(
        result_dir / "frontend-arms.json",
        {"unit": "us_per_gdn_layer", "rows": rows},
        config=config,
        warmup=SWEEP_WARMUP,
        repeats=SWEEP_REPEATS,
    )

    assert result_path.is_file() and manifest_path.is_file()
    assert len(rows) == len(SLOT_PATTERNS) * len(PERFORMANCE_BATCHES)
    for row in rows:
        for arm in arms:
            assert row[arm]["graph_median_us"] > 0


# ---------------------------------------------------------------------------
# 完整 GDN layer 与端到端
# ---------------------------------------------------------------------------

LAYER_BATCHES = (1, 2, 4, 8)
# 整层口径的**轮间**方差大于轮内：同一格在不同轮里差过 20%（分配顺序、时钟与热状态都在变）。
# 单轮的 median/p90 描述不了这件事，所以多跑几轮并交替 backend 顺序，报告轮间中位数与极差。
LAYER_ROUNDS = 3
E2E_EXACT_CONCURRENCY = (1, 2, 4, 8)
E2E_NON_EXACT_CONCURRENCY = (3, 7)
E2E_PAIRED_GROUPS = 5
MODEL_ROOT = Path(os.path.expanduser("~/huggingface"))


@contextlib.contextmanager
def _temporary_process_group():
    """自建自销默认进程组。

    `ColumnParallelLinear` 需要它，而同模块里的端到端用例由 `LLM` 自己
    `init_process_group`；留着不销毁会直接报 "initialize the default process group twice"。
    """
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method="tcp://localhost:29634", world_size=1, rank=0)
    try:
        yield
    finally:
        if created:
            dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.slow
def test_full_gdn_layer_sweep_writes_result_document():
    """整层口径：frontend 之外的 projection / gate / state / recurrence / 输出投影都计入。

    24 层各自持有独立权重与 state：单层四个 projection 合计约 84 MiB，反复测同一层会让
    权重留在缓存热区，整层耗时会系统性偏低，frontend 的占比因此被高估。
    """
    result_dir = Path(os.environ.get("NANO_VLLM_GDN_FRONTEND_RESULT_DIR", RESULT_DIR))
    result_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    with _temporary_process_group():
        torch.set_default_device("cuda")
        torch.set_default_dtype(torch.bfloat16)
        try:
            for batch in LAYER_BATCHES:
                workload = build_layer_workload(batch)
                row = {"batch": batch, "rounds": []}
                for round_index in range(LAYER_ROUNDS):
                    backends = ("cuda", "unfused") if round_index % 2 else ("unfused", "cuda")
                    measurements = {"round": round_index, "order": list(backends)}
                    for backend in backends:
                        for execution, use_graph in (("eager", False), ("exact_batch_cuda_graph", True)):
                            stats = measure_layer(
                                workload,
                                backend,
                                warmup=SWEEP_WARMUP,
                                repeats=SWEEP_REPEATS,
                                use_cuda_graph=use_graph,
                            )
                            measurements[f"{backend}_{execution}"] = {
                                "median_us": stats.median_us,
                                "p90_us": stats.p90_us,
                                "samples": len(stats.samples_us),
                            }
                    row["rounds"].append(measurements)
                rows.append(row)
                del workload
                torch.cuda.empty_cache()
        finally:
            torch.set_default_device(default_device)
            torch.set_default_dtype(default_dtype)

    config = {
        "benchmark": "gdn-decode-frontend-layer",
        "batches": list(LAYER_BATCHES),
        "layers_per_sample": GDN_LAYERS,
        "geometry": "qwen3.5-4b/bf16/tp1",
        "backends": ["unfused", "cuda"],
        "execution": ["eager", "exact_batch_cuda_graph"],
        "seed": 20260909,
        "rounds": LAYER_ROUNDS,
        "defaults": {"warmup": SWEEP_WARMUP, "repeats": SWEEP_REPEATS},
    }
    result_path, manifest_path = write_result_document(
        result_dir / "full-layer.json",
        {"unit": "us_per_gdn_layer", "rows": rows},
        config=config,
        warmup=SWEEP_WARMUP,
        repeats=SWEEP_REPEATS,
    )

    assert result_path.is_file() and manifest_path.is_file()
    assert len(rows) == len(LAYER_BATCHES)
    for row in rows:
        assert len(row["rounds"]) == LAYER_ROUNDS


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.optional
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_end_to_end_paired_runs_write_result_document(enforce_eager):
    """A0（unfused）与 C（cuda）的成对端到端运行；每组交替先后顺序，避免系统性漂移。

    `enforce_eager=False` 这一档同时给出精确 bucket 的 graph 格（并发 1/2/4/8）与非精确
    bucket 的 eager 格（并发 3/7）——后者由 `_hybrid_decode_needs_eager` 路由，每格实际
    走了哪条路径由 `execution` 字段记录，而不是从 `enforce_eager` 推断。

    每格在独立进程里跑：同进程串行建引擎时本仓库有一个与本工作线无关的既有缺陷（见
    `run_e2e_cell_in_subprocess` 的说明），且每格独占进程也消除跨引擎的 allocator 污染。

    这里报告 TPOT 与 **P99** ITL：既有 `steploop` harness 算的是 P99，比计划 §6.3 要求的
    P90 更严；不为了对齐字面而另造一套分位数口径。
    """
    model_dir = MODEL_ROOT / "Qwen3.5-4B"
    if not model_dir.is_dir():
        pytest.skip(f"需要本地 {model_dir}")
    result_dir = Path(os.environ.get("NANO_VLLM_GDN_FRONTEND_RESULT_DIR", RESULT_DIR))
    result_dir.mkdir(parents=True, exist_ok=True)

    prompt_len, output_len = 128, 256
    concurrencies = (*E2E_EXACT_CONCURRENCY, *E2E_NON_EXACT_CONCURRENCY)
    rows = []
    for group in range(E2E_PAIRED_GROUPS):
        order = ("cuda", "unfused") if group % 2 else ("unfused", "cuda")
        for backend in order:
            for concurrency in concurrencies:
                observation = run_e2e_cell_in_subprocess(
                    model_path=str(model_dir),
                    backend=backend,
                    enforce_eager=enforce_eager,
                    concurrency=concurrency,
                    prompt_len=prompt_len,
                    output_len=output_len,
                )
                rows.append(
                    {
                        "group": group,
                        "order": list(order),
                        "backend": backend,
                        "concurrency": concurrency,
                        "enforce_eager": enforce_eager,
                        **observation,
                    }
                )

    config = {
        "benchmark": "gdn-decode-frontend-e2e",
        "model": str(model_dir),
        "weights": "bf16",
        "kv": "fp16+flash_attn+block256",
        "prompt_len": prompt_len,
        "output_len": output_len,
        "concurrency": list(concurrencies),
        "exact_bucket_concurrency": list(E2E_EXACT_CONCURRENCY),
        "non_exact_bucket_concurrency": list(E2E_NON_EXACT_CONCURRENCY),
        "enforce_eager": enforce_eager,
        "paired_groups": E2E_PAIRED_GROUPS,
        "sampling": "greedy",
        # 并发不得落在最大 graph bucket 上，见 `run_e2e_cell` 的说明。
        "max_num_seqs": "max(concurrency, 16)",
        "seed": 20260909,
    }
    suffix = "eager" if enforce_eager else "graph"
    result_path, manifest_path = write_result_document(
        result_dir / f"e2e-{suffix}.json", {"rows": rows}, config=config
    )

    assert result_path.is_file() and manifest_path.is_file()
    assert len(rows) == E2E_PAIRED_GROUPS * 2 * len(concurrencies)
    ok_rows = [row for row in rows if row["status"] == "ok"]
    assert ok_rows, "整轮没有任何成功格，harness 本身有问题而不是被测路径"
    for row in ok_rows:
        assert row["tpot_s"] and row["tpot_s"] > 0, row
        assert row["observed_frontend"] == [row["backend"]], row
