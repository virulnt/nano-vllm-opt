"""Qwen3.5 GDN decode frontend 的四臂对照 harness（计划 §6.1）。

四条臂消费同一份 history / projection / weight / slots，各自把 conv state **原地**更新完，
并交出 FLA recurrence 真正需要的连续 Q/K/V。计时边界按 §6.1：起点在 raw projection 之后，
终点在 conv state 已更新且 Q/K/V 已连续化之后；FLA 的隐藏 contiguous copy 计入臂内，不
移到窗口外。projection、gate、recurrent state 与 backend 不属于 frontend。

| 臂 | frontend |
| --- | --- |
| `a0_current` | 现生产路径：pool gather → 逐序列 `cat`+`conv1d`+SiLU → stack/scatter → Q/K `repeat_interleave` |
| `a1_grouped` | 同一 conv/history，去掉 repeat，直接交出连续 grouped QKV |
| `b_fla_conv` | FLA Triton `causal_conv1d_update(activation=None)` + 当前口径 SiLU，含 pool gather/scatter |
| `c_cuda` | 本计划的 slot-aware CUDA producer |

B 臂刻意用 `activation=None`：FLA 内置的 `silu` 在 FP32 累加值上直接算 SiLU 再舍回 BF16，
比生产路径少一次中间舍入。让强 baseline 靠删掉一个舍入点变快，比出来的就不是同一个函数。

L2 口径：一次采样 = 顺序跑 `layers` 层各自的 pool（默认 24，即 Qwen3.5-4B 的 GDN 层数），
报告除以层数后的每层耗时；CUDA graph 臂捕获的也是这 24 次调用。轮换是为了不让同一层的
state 和权重在采样之间一直留在 L2，但**真正被触碰的字节是 `layers × (64 KiB 权重 + B ×
160 KiB)`，不是 pool 的分配量**：B=1 约 5.4 MiB、B=8 约 31 MiB，都在 48 MiB L2 之内，只有
B≥16 才真正溢出。因此小 B 档仍是 L2 驻留口径，绝对值偏乐观；真实 decode 里 GDN 层之间还
夹着模型其余权重，会把这些 state 冲出 L2。跨臂的比值不受该偏置影响（四臂同口径），
绝对带宽结论则只在大 B 档成立。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tests.benchmarks.timing import TimingStats, measure_cuda_us
from tests.helpers.gdn_frontend_oracle import (
    QWEN35_4B_GEOMETRY,
    GdnFrontendGeometry,
    bf16_grid_steps,
    causal_conv_update_qkv_ref,
    split_grouped_qkv,
)

__all__ = [
    "FRONTEND_ARMS",
    "GDN_LAYERS",
    "FrontendWorkload",
    "LayerWorkload",
    "arm_callable",
    "build_layer_workload",
    "build_workload",
    "compare_arm_to_oracle",
    "measure_arm",
    "measure_arm_cuda_graph",
    "measure_layer",
    "run_e2e_cell",
    "run_e2e_cell_in_subprocess",
]

FRONTEND_ARMS = ("a0_current", "a1_grouped", "b_fla_conv", "c_cuda")
GDN_LAYERS = 24
SLOT_PATTERNS = ("contiguous", "shuffled")


@dataclass(frozen=True)
class FrontendWorkload:
    """一份跨臂共享的 frontend 输入；`conv_pools` 每层一份，用于轮换 L2 工作集。

    `conv_pools` 形状 ``(layers, capacity, conv_dim, kernel)``，臂会**原地**改写其中
    `state_slots` 指向的行；调用方要比较 state 时自行 snapshot。
    """

    conv_pools: torch.Tensor
    weight: torch.Tensor
    projected: torch.Tensor
    state_slots: torch.Tensor
    geometry: GdnFrontendGeometry

    @property
    def layers(self) -> int:
        return self.conv_pools.shape[0]

    @property
    def batch(self) -> int:
        return self.projected.shape[0]

    def snapshot(self) -> torch.Tensor:
        return self.conv_pools.clone()

    def restore(self, snapshot: torch.Tensor) -> None:
        self.conv_pools.copy_(snapshot)


def build_workload(
    batch: int,
    *,
    capacity: int = 128,
    layers: int = GDN_LAYERS,
    slot_pattern: str = "shuffled",
    seed: int = 20260909,
    geometry: GdnFrontendGeometry = QWEN35_4B_GEOMETRY,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> FrontendWorkload:
    """构造四臂共享的输入。

    Args:
        batch: decode 序列数；每条恰好 1 个 query token。
        capacity: state pool 槽位数，必须不小于 `batch`。
        layers: 轮换的层数，决定 L2 工作集大小。
        slot_pattern: ``"contiguous"`` 取 ``0..batch-1``，``"shuffled"`` 取整个 pool 的
            随机互异子集——真实调度下 slot 由分配顺序决定，连续只是特例。
        seed: 固定随机源。
        geometry / device / dtype: 冻结工作点，默认 Qwen3.5-4B / CUDA / BF16。

    Raises:
        ValueError: `slot_pattern` 未知或 capacity 装不下 batch。
    """
    if capacity < batch:
        raise ValueError(f"capacity {capacity} 装不下 batch {batch}")
    if slot_pattern not in SLOT_PATTERNS:
        raise ValueError(f"未知 slot_pattern {slot_pattern!r}，可选 {SLOT_PATTERNS}")

    generator = torch.Generator(device=device).manual_seed(seed)
    conv_pools = torch.randn(
        layers, capacity, geometry.conv_dim, 4, generator=generator, device=device, dtype=dtype
    )
    weight = (
        torch.randn(geometry.conv_dim, 4, generator=generator, device=device, dtype=torch.float32) * 0.5
    ).to(dtype)
    projected = torch.randn(batch, geometry.conv_dim, generator=generator, device=device, dtype=dtype)
    if slot_pattern == "contiguous":
        slots = torch.arange(batch, dtype=torch.int64, device=device)
    else:
        slots = torch.randperm(capacity, generator=generator, device=device)[:batch].to(torch.int64)
    return FrontendWorkload(conv_pools, weight, projected, slots, geometry)


def _a0_current(
    projected: torch.Tensor, conv_pool: torch.Tensor, weight: torch.Tensor, slots: torch.Tensor,
    geometry: GdnFrontendGeometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """现生产 `Qwen3_5GatedDeltaNet._causal_conv` 的 decode 分支 + Q/K `repeat_interleave`。

    逐序列 `cat`/`conv1d` 与 host 侧 Python 循环都是这条臂的真实成本，不做批量化改写。
    """
    conv_dim = geometry.conv_dim
    states = conv_pool.index_select(0, slots)
    outputs = []
    next_states = []
    for index in range(projected.shape[0]):
        current = projected[index : index + 1].transpose(0, 1)
        history_and_current = torch.cat((states[index], current), dim=-1)
        convolved = F.conv1d(history_and_current.unsqueeze(0), weight.unsqueeze(1), groups=conv_dim)
        outputs.append(F.silu(convolved[0, :, 1:].transpose(0, 1)))
        next_states.append(history_and_current[:, -4:])
    conv_pool.index_copy_(0, slots, torch.stack(next_states))
    activated = torch.cat(outputs, dim=0)

    batch = activated.shape[0]
    key_dim = geometry.key_dim
    repeats = geometry.repeats
    query = activated[:, :key_dim].view(1, batch, geometry.num_key_heads, geometry.key_head_dim)
    key = activated[:, key_dim : 2 * key_dim].view(1, batch, geometry.num_key_heads, geometry.key_head_dim)
    value = activated[:, 2 * key_dim :].view(1, batch, geometry.num_value_heads, geometry.value_head_dim)
    return query.repeat_interleave(repeats, dim=2), key.repeat_interleave(repeats, dim=2), value.contiguous()


def _a1_grouped(
    projected: torch.Tensor, conv_pool: torch.Tensor, weight: torch.Tensor, slots: torch.Tensor,
    geometry: GdnFrontendGeometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """与 A0 同一 conv/history，只把 Q/K 的显式复制换成连续 grouped 输出。"""
    conv_dim = geometry.conv_dim
    states = conv_pool.index_select(0, slots)
    outputs = []
    next_states = []
    for index in range(projected.shape[0]):
        current = projected[index : index + 1].transpose(0, 1)
        history_and_current = torch.cat((states[index], current), dim=-1)
        convolved = F.conv1d(history_and_current.unsqueeze(0), weight.unsqueeze(1), groups=conv_dim)
        outputs.append(F.silu(convolved[0, :, 1:].transpose(0, 1)))
        next_states.append(history_and_current[:, -4:])
    conv_pool.index_copy_(0, slots, torch.stack(next_states))
    return split_grouped_qkv(torch.cat(outputs, dim=0), geometry)


def _b_fla_conv(
    projected: torch.Tensor, conv_pool: torch.Tensor, weight: torch.Tensor, slots: torch.Tensor,
    geometry: GdnFrontendGeometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FLA Triton conv update 作强 baseline；gather/scatter 与 SiLU 都留在臂内。

    FLA 的 cache 参数是 ``[B, C, W]`` 稠密张量、就地更新，没有 slot 间接寻址，所以
    pool 的 gather 与 scatter 无法省掉——这正是 §8.1 里 slot-indexed conv 属于后续
    分支、而不是本臂已有能力的原因。
    """
    from fla.modules.conv.triton.ops import causal_conv1d_update

    states = conv_pool.index_select(0, slots)
    convolved, _ = causal_conv1d_update(projected, states, weight=weight, activation=None)
    conv_pool.index_copy_(0, slots, states)
    activated = F.silu(convolved.float()).to(convolved.dtype)
    return split_grouped_qkv(activated, geometry)


def _c_cuda(
    projected: torch.Tensor, conv_pool: torch.Tensor, weight: torch.Tensor, slots: torch.Tensor,
    geometry: GdnFrontendGeometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from operators.gdn.cuda import causal_conv_update_qkv

    return causal_conv_update_qkv(
        projected,
        conv_pool,
        weight,
        slots,
        num_key_heads=geometry.num_key_heads,
        head_dim=geometry.key_head_dim,
    )


_ARMS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
    "a0_current": _a0_current,
    "a1_grouped": _a1_grouped,
    "b_fla_conv": _b_fla_conv,
    "c_cuda": _c_cuda,
}


def arm_callable(arm: str):
    """返回一条臂的实现；未知臂名显式报错，不静默落回其它臂。"""
    if arm not in _ARMS:
        raise ValueError(f"未知 frontend 臂 {arm!r}，可选 {FRONTEND_ARMS}")
    return _ARMS[arm]


def _sweep_layers(arm: str, workload: FrontendWorkload) -> None:
    """一次采样：顺序跑 `layers` 层各自的 pool，保证工作集超出 L2。"""
    implementation = arm_callable(arm)
    for layer in range(workload.layers):
        implementation(
            workload.projected,
            workload.conv_pools[layer],
            workload.weight,
            workload.state_slots,
            workload.geometry,
        )


def measure_arm(arm: str, workload: FrontendWorkload, *, warmup: int, repeats: int) -> TimingStats:
    """eager 口径：返回**每层** frontend 耗时的样本统计（µs）。

    conv state 会被真实改写，因此每个样本的 history 都与上一次不同。这不影响耗时——
    conv 的访存与算术量与数值无关——但会让 state 逐步偏离初态，正确性比对必须另跑。
    """
    stats = measure_cuda_us(
        lambda: _sweep_layers(arm, workload), warmup=warmup, repeats=repeats
    )
    layers = workload.layers
    return TimingStats(
        samples_us=tuple(sample / layers for sample in stats.samples_us),
        median_us=stats.median_us / layers,
        p90_us=stats.p90_us / layers,
    )


def measure_arm_cuda_graph(
    arm: str, workload: FrontendWorkload, *, warmup: int, repeats: int
) -> TimingStats:
    """精确 batch 的 CUDA graph 口径；捕获的同样是 24 层顺序调用。

    只捕获精确 batch——padding 行会把结果写进它携带的 slot，见
    `tests/quantization/test_gdn_frontend_cudagraph.py`。
    """
    _sweep_layers(arm, workload)  # JIT / autotune 必须在 capture 之前完成
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _sweep_layers(arm, workload)
    torch.cuda.synchronize()

    stats = measure_cuda_us(graph.replay, warmup=warmup, repeats=repeats)
    layers = workload.layers
    return TimingStats(
        samples_us=tuple(sample / layers for sample in stats.samples_us),
        median_us=stats.median_us / layers,
        p90_us=stats.p90_us / layers,
    )


def compare_arm_to_oracle(arm: str, workload: FrontendWorkload, *, layer: int = 0) -> dict:
    """把一条臂与独立 oracle 对拍，返回网格步数、相对 L2 与 state 判定。

    在 workload 的副本上执行，不改动调用方的 pool。
    """
    geometry = workload.geometry
    pool = workload.conv_pools[layer].clone()
    reference_pool = pool.clone()
    projected = workload.projected
    slots = workload.state_slots

    query, key, value = arm_callable(arm)(projected, pool, workload.weight, slots, geometry)
    expected_q, expected_k, expected_v, next_state = causal_conv_update_qkv_ref(
        projected, reference_pool, workload.weight, slots, geometry
    )
    expected_pool = reference_pool.clone()
    expected_pool.index_copy_(0, slots, next_state)

    contiguity = {
        "query_contiguous": bool(query.is_contiguous()),
        "key_contiguous": bool(key.is_contiguous()),
        "value_contiguous": bool(value.is_contiguous()),
    }
    if arm == "a0_current":
        # A0 交出的是 H=32 的等价重复表示；比较前折回 Hk 个 head（折叠产生的 strided
        # view 不能反过来污染上面记录的连续性判定）。
        repeats = geometry.repeats
        query = query[:, :, ::repeats]
        key = key[:, :, ::repeats]

    actual = torch.cat(
        [tensor.reshape(workload.batch, -1) for tensor in (query, key, value)], dim=-1
    )
    expected = torch.cat(
        [tensor.reshape(workload.batch, -1) for tensor in (expected_q, expected_k, expected_v)], dim=-1
    )
    return {
        "arm": arm,
        "max_grid_steps": int(bf16_grid_steps(actual, expected).max()),
        "relative_l2": float((actual.float() - expected.float()).norm() / expected.float().norm()),
        "conv_state_bitwise_equal": bool(torch.equal(pool, expected_pool)),
        **contiguity,
    }


# ---------------------------------------------------------------------------
# 完整 GDN layer：frontend 之外的 projection / gate / state / recurrence / 输出投影
# 都算进来，用于判断 frontend 的提速在整层里还剩多少
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerWorkload:
    """`layers` 个真实 `Qwen3_5GatedDeltaNet`，各自绑定独立的 conv/recurrent state。

    权重也逐层独立：单层的四个 projection 合计约 84 MiB，反复测同一层会让权重整份留在
    L2 与 DRAM 的热区，测出来的整层耗时会系统性偏低。一次采样顺序跑完 `layers` 层。
    """

    modules: tuple
    pools: tuple
    hidden: torch.Tensor
    state_slots: torch.Tensor

    @property
    def layers(self) -> int:
        return len(self.modules)


def build_layer_workload(
    batch: int,
    *,
    layers: int = GDN_LAYERS,
    capacity: int = 16,
    hidden_size: int = 2560,
    seed: int = 20260909,
    slot_pattern: str = "shuffled",
) -> LayerWorkload:
    """构造 `layers` 个 Qwen3.5-4B 几何的真实 GDN 层与各自的 state pool。

    调用方需自行保证默认进程组已初始化（`ColumnParallelLinear` 需要）。
    """
    from types import SimpleNamespace

    from myvllm.engine.hybrid_state import HybridStatePool, bind_hybrid_state_to_modules
    from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet

    if capacity < batch:
        raise ValueError(f"capacity {capacity} 装不下 batch {batch}")
    config = SimpleNamespace(
        hidden_size=hidden_size,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
        rms_norm_eps=1e-6,
        dtype=torch.bfloat16,
    )
    torch.manual_seed(seed)
    modules = []
    pools = []
    for _ in range(layers):
        module = Qwen3_5GatedDeltaNet(config).cuda().to(torch.bfloat16)
        for parameter in module.parameters():
            parameter.requires_grad_(False)
            if parameter.dtype.is_floating_point:
                parameter.data.normal_(0, 0.02)
        module.A_log.data = torch.randn(32, device="cuda", dtype=torch.float32)
        module.dt_bias.data = torch.ones(32, device="cuda", dtype=torch.float32)
        pool = HybridStatePool(config, capacity, torch.device("cuda"))
        bind_hybrid_state_to_modules(module, pool)
        pool.conv_states.normal_(0, 0.3)
        pool.recurrent_states.normal_(0, 0.1)
        modules.append(module)
        pools.append(pool)

    hidden = torch.randn(batch, hidden_size, device="cuda", dtype=torch.bfloat16)
    if slot_pattern == "contiguous":
        slots = torch.arange(batch, dtype=torch.int64, device="cuda")
    elif slot_pattern == "shuffled":
        slots = torch.randperm(capacity, device="cuda")[:batch].to(torch.int64)
    else:
        raise ValueError(f"未知 slot_pattern {slot_pattern!r}，可选 {SLOT_PATTERNS}")
    return LayerWorkload(tuple(modules), tuple(pools), hidden, slots)


def _sweep_layer_stack(workload: LayerWorkload) -> None:
    from myvllm.utils.context import reset_context, set_context

    batch = workload.hidden.shape[0]
    set_context(
        False,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda"),
        query_lengths=(1,) * batch,
        state_slots=workload.state_slots,
    )
    try:
        for module in workload.modules:
            module(workload.hidden)
    finally:
        reset_context()


def measure_layer(
    workload: LayerWorkload, backend: str, *, warmup: int, repeats: int, use_cuda_graph: bool
) -> TimingStats:
    """返回**每层**完整 GDN forward 的耗时统计（µs）。

    `use_cuda_graph` 时捕获的是同一串 `layers` 次调用；只捕获精确 batch，理由同
    `measure_arm_cuda_graph`。
    """
    for module in workload.modules:
        module.decode_frontend_backend = backend

    if use_cuda_graph:
        _sweep_layer_stack(workload)  # JIT / autotune 必须在 capture 之前完成
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _sweep_layer_stack(workload)
        torch.cuda.synchronize()
        stats = measure_cuda_us(graph.replay, warmup=warmup, repeats=repeats)
    else:
        stats = measure_cuda_us(lambda: _sweep_layer_stack(workload), warmup=warmup, repeats=repeats)

    layers = workload.layers
    return TimingStats(
        samples_us=tuple(sample / layers for sample in stats.samples_us),
        median_us=stats.median_us / layers,
        p90_us=stats.p90_us / layers,
    )


# ---------------------------------------------------------------------------
# 端到端：每格一个子进程
# ---------------------------------------------------------------------------


def run_e2e_cell(
    model_path: str,
    backend: str,
    *,
    enforce_eager: bool,
    concurrency: int,
    prompt_len: int,
    output_len: int,
) -> dict:
    """建一个引擎、跑一格并发，返回 TPOT / ITL 观测与本步实际执行路径。

    每次调用只应在一个刚启动的进程里执行一次，见 `run_e2e_cell_in_subprocess`。
    """
    from myvllm import LLM, SamplingParams
    from tests.benchmarks.serving_common import warmup_shapes
    from tests.benchmarks.steploop import run_decode_diagnostic

    engine = LLM(
        model_path,
        gdn_decode_frontend_backend=backend,
        enforce_eager=enforce_eager,
        enable_prefix_cache=False,
        attention_backend="flash_attn",
        kvcache_block_size=256,
        max_model_len=prompt_len + output_len + 64,
        max_num_batched_tokens=prompt_len + output_len + 64,
        # 不用 max(concurrency, 8)：本仓库当前在 decode batch 恰好等于 max_num_seqs
        # （即 `capture_cudagraph` 最先捕获的那个最大 bucket）时会触发一个既有的
        # illegal memory access，两种 frontend 都会中招，`enforce_eager=True` 与
        # max_num_seqs=16 都不复现。留出余量让被测并发都不落在最大 bucket 上，
        # 使 graph 档可测；这不是修复，缺陷本身另行报告。
        max_num_seqs=max(concurrency, 16),
    )
    try:
        def params(tokens):
            return SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True)

        # Triton autotune 与 graph 捕获都要落在计时之外：一次调优会整段落进某个 token
        # 间隔，测到的是调优而不是推理。
        warmup_shapes(engine, params, prompt_len, max_batch=concurrency)
        prompts = [
            [(index * 131 + step) % 30000 for step in range(prompt_len)] for index in range(concurrency)
        ]
        # 计数器是引擎生命周期累计值，warmup 的那些 step 也在里面；只有取差值才是
        # 测量窗口内的路径分布。
        before = dict(engine.model_runner.decode_execution_counts)
        summary = run_decode_diagnostic(engine, prompts, params(output_len)).summary()
        after = engine.model_runner.decode_execution_counts
        # frontend 从引擎读回，不回显入参：绑定若失效，结果表不该仍然标成 "cuda"。
        bound = {
            module.decode_frontend_backend
            for module in engine.model_runner.model.modules()
            if type(module).__name__ == "Qwen3_5GatedDeltaNet"
        }
        return {
            "status": "ok",
            "tpot_s": summary["decode_interval_mean_s"],
            "itl_p99_s": summary["decode_interval_p99_s"],
            "output_tok_s": summary["output_tok_s"],
            "output_tokens": summary["output_tokens"],
            "kv_blocks": engine.config.num_kvcache_blocks,
            "max_num_seqs": engine.config.max_num_seqs,
            "observed_frontend": sorted(bound),
            "gdn_layers": engine.model_runner.gdn_decode_frontend_layers,
            # 一次运行里两种路径会混合：序列陆续结束会让 decode batch 落到非 bucket 值，
            # 那些步按 exact-bucket 策略走 eager。只记最后一步会把这件事说错。
            "execution_counts": {key: after[key] - before.get(key, 0) for key in after},
        }
    finally:
        from helpers import close_engine

        close_engine(engine)


_E2E_WORKER = """
import json, sys
sys.path[:0] = [{root!r}, {tests_root!r}]
from tests.benchmarks.gdn_frontend import run_e2e_cell
from tests.benchmarks.protocol import RESULT_PREFIX
print(RESULT_PREFIX + json.dumps(run_e2e_cell(**json.loads({payload!r}))), flush=True)
"""


def run_e2e_cell_in_subprocess(timeout_s: float = 1800.0, **cell_kwargs) -> dict:
    """在独立进程里跑一格端到端。

    同进程串行建两个引擎、且第二个要捕获 CUDA graph 时，本仓库当前会命中一个既有缺陷
    （engine A 正常退出后，engine B 的 graph 路径触发 illegal memory access；全 eager 串行
    与"单引擎 + 小显存预算"都正常）。这与 GDN frontend 无关，修复它属于另一条改动；
    每格一个进程既绕开它，也顺带消除跨引擎的 allocator 与 graph pool 污染，本来就是更
    干净的测量协议。
    """
    import json
    import subprocess
    import sys
    from pathlib import Path

    from tests.benchmarks.protocol import RESULT_PREFIX

    root = str(Path(__file__).resolve().parents[2])
    script = _E2E_WORKER.format(
        root=root, tests_root=str(Path(root) / "tests"), payload=json.dumps(cell_kwargs)
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout_s
    )
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    # 失败格按 `.claude/rules/benchmarks.md` 原样保留错误证据并继续采集其余格，
    # 而不是让一格失败抹掉整轮结果；调用方负责在结果里区分 ok 与 error。
    return {
        "status": "error",
        "returncode": completed.returncode,
        "error": (completed.stdout[-1500:] + completed.stderr[-1500:]).strip(),
    }
