"""``ExecutionPlan`` -> 可调用 GEMM 后端的解析层。

``scheme.py`` 只判断"这份产物对应哪个执行方案"，纯语义、不碰 kernel；本模块负责
"这个执行方案该调哪个 ``operators`` 实现"，两层解耦后换算子实现不用碰 scheme.py，
scheme.py 新增匹配规则也不用碰这里的 dispatch 细节以外的东西（spec §7）。

返回的 callable 统一是 ``(a_q, b_q, a_scale, b_scale, out_dtype) -> Tensor`` 签名，
与 ``operators.gemm.triton.int8_gemm`` 对齐，供 ``linear.py`` 的 ``_forward_w8a8``
不区分方案地调用。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Callable, Protocol

import torch

from myvllm.quant.artifact import dump_canonical_json
from myvllm.quant.dispatch import current_runtime_signature
from myvllm.quant.scheme import ExecutionPlan

logger = logging.getLogger("myvllm.quant.backend")

_FP8_GEMM_BACKENDS = ("auto_probe", "scaled_mm", "triton_epilogue")


class LinearGemm(Protocol):
    """量化线性层统一调用约定。

    输入为量化激活/权重及其 FP32 scale，返回 ``out_dtype`` 的 ``(M, N)`` 张量；实现
    必须在不可用时显式报错，不能自行切换到另一个 backend。
    """

    def __call__(
        self,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor: ...


def resolve_linear_backend(
    plan: ExecutionPlan,
    *,
    n: int | None = None,
    k: int | None = None,
    output_dtype: torch.dtype | None = None,
    fp8_gemm_backend: str = "auto_probe",
) -> Callable[..., torch.Tensor]:
    """按执行方案解析 GEMM 后端；不可用的方案或组合显式报错，不做静默回退。

    ``n``/``k``/``output_dtype`` 只有 ``plan is W8A8_FP8`` 且
    ``fp8_gemm_backend="auto_probe"`` 时才用得上（探测吞吐需要真实形状与目标 dtype），
    INT8 分支忽略这些参数。
    """
    if plan is ExecutionPlan.W8A8_INT8:
        from operators.gemm.triton import int8_gemm

        return int8_gemm
    if plan is ExecutionPlan.W8A8_FP8:
        if fp8_gemm_backend not in _FP8_GEMM_BACKENDS:
            raise ValueError(
                f"w8a8_fp8_gemm_backend 必须是 {_FP8_GEMM_BACKENDS} 之一，"
                f"实际 {fp8_gemm_backend!r}"
            )
        if fp8_gemm_backend == "scaled_mm":
            return _scaled_mm_backend()
        if fp8_gemm_backend == "triton_epilogue":
            return _triton_epilogue_backend()
        # auto_probe 按 (N, K, output_dtype) 的真实测量选路，而非仅探测可用性；
        # 测量协议与结论由 benchmark 和 results 维护。
        if n is None or k is None or output_dtype is None:
            raise ValueError("auto_probe 需要 n/k/output_dtype 才能实测选路")
        return _auto_probe_backend(n, k, output_dtype)
    raise AssertionError(f"未知执行方案：{plan!r}")  # ExecutionPlan 已穷举，理论不可达


def _scaled_mm_backend() -> Callable[..., torch.Tensor]:
    from operators.quant_fp8.pytorch import fp8_gemm_scaled_mm

    return fp8_gemm_scaled_mm


def _triton_epilogue_backend() -> Callable[..., torch.Tensor]:
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    return fp8_gemm_triton_epilogue


# ---------------------------------------------------------------------------
# auto_probe：按 (N, K, out_dtype) 缓存的一次性实测选路，Commit 6 起跨进程持久化。
#
# M 分区点用真实 GPU 实测钉死（RTX 4070 SUPER，见
# `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §8 Commit 6）：Commit 4
# 遗留的 3 点方案（1/64/512）会把 [2,64] 与 [65,512] 各当成一个整体分派，但真实
# per-M 吞吐扫描显示 Qwen3-4B 四类投影里 3 个存在真实交叉点，且都落在这两个区间
# 内部——`qkv_proj` 在 M≈48 从 scaled_mm 翻到 triton_epilogue（3 点方案把 [2,64]
# 整体分给 triton_epilogue，对 M∈[2,47] 是错误决策）；`o_proj`/`down_proj` 在
# M≈96 从 scaled_mm 翻到 triton_epilogue（3 点方案把 (64,512] 整体分给
# triton_epilogue，对 M∈(64,95] 同样错误）；`gate_up_proj` 全程 triton_epilogue
# 更快，3 点与细粒度结论一致。细粒度点集直接取自实测扫描用的档位，不是猜的。
_AUTO_PROBE_M_POINTS: tuple[int, ...] = (
    1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096,
)
_AUTO_PROBE_WARMUP = 5
_AUTO_PROBE_REPEAT = 20
# M 点集或测量方法变了必须在这里体现，否则磁盘缓存里旧点集的 decisions 会被新
# `_bucket_for_m` 用错误的 key 结构消费（`_auto_probe_backend` 靠这个版本号让
# 陈旧缓存条目自然失效为 cache miss，不是静默复用不匹配的分区）。
FP8_AUTO_PROBE_VERSION = "fp8-gemm-auto-probe-v2-15pt"

_auto_probe_cache: dict[tuple[int, int, str], dict[int, str]] = {}
_auto_probe_lock = threading.Lock()


def _probe_cache_path() -> Path:
    """跨进程复用的 auto_probe 测量缓存路径；env var 用于测试隔离与用户覆盖。"""
    override = os.environ.get("NANO_VLLM_FP8_AUTO_PROBE_CACHE")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "nano-vllm-opt" / "fp8_gemm_auto_probe.json"


def _probe_signature() -> dict:
    """决定一条缓存记录能否被当前进程复用的完整签名。

    复用 `dispatch.py` 已有的运行时 ABI 签名（GPU capability/torch/triton），
    额外把 `FP8_AUTO_PROBE_VERSION`（覆盖 M 点集与测量方法）与
    `_AUTO_PROBE_M_POINTS` 本身一起编码，双重保证——签名和点集任一变化都会让
    旧记录在比对时不匹配，自然退化成 cache miss 重新测量，而不是用不匹配的
    M 分区去消费陈旧 decisions。
    """
    runtime = current_runtime_signature()
    return {
        "gpu_capability": list(runtime.gpu_capability),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "",
        "torch_version": runtime.torch_version,
        "triton_version": runtime.triton_version,
        "probe_version": FP8_AUTO_PROBE_VERSION,
        "m_points": list(_AUTO_PROBE_M_POINTS),
    }


def _load_cached_decisions(n: int, k: int, output_dtype: torch.dtype) -> dict[int, str] | None:
    """磁盘缓存读取；文件不存在/损坏/签名不匹配一律当 cache miss，不报错。

    这是一份纯性能优化的软缓存（决策仍来自真实测量，只是避免重复测），损坏或
    过期的缓存条目退化为重新测量，不属于 `CLAUDE.md` 禁止的"目标 kernel/格式/
    路径不可用时静默 fallback"——那条不变式管的是选错执行路径，这里选路结果
    与磁盘缓存是否命中无关，只影响是否要重新花时间测量。
    """
    path = _probe_cache_path()
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload["entries"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.info("W8A8_FP8_AUTO_PROBE_CACHE 读取失败，忽略并重新测量：%r", exc)
        return None
    if not isinstance(entries, list):
        logger.info("W8A8_FP8_AUTO_PROBE_CACHE entries 不是数组，忽略并重新测量")
        return None
    signature = _probe_signature()
    out_dtype_str = str(output_dtype)
    expected_points = set(_AUTO_PROBE_M_POINTS)
    for entry in entries:
        if not isinstance(entry, dict):
            logger.info("W8A8_FP8_AUTO_PROBE_CACHE 条目不是 object，忽略并重新测量")
            return None
        if (
            entry.get("signature") == signature
            and entry.get("n") == n
            and entry.get("k") == k
            and entry.get("out_dtype") == out_dtype_str
        ):
            try:
                raw_decisions = entry["decisions"]
                if not isinstance(raw_decisions, dict):
                    raise TypeError("decisions 必须是 object")
                decisions = {int(m): name for m, name in raw_decisions.items()}
                if set(decisions) != expected_points:
                    raise ValueError("decisions 未完整覆盖当前 M 点集")
                if any(name not in _FP8_GEMM_BACKENDS[1:] for name in decisions.values()):
                    raise ValueError("decisions 包含未知 GEMM 后端")
                return decisions
            except (KeyError, ValueError, TypeError) as exc:
                logger.info(
                    "W8A8_FP8_AUTO_PROBE_CACHE 条目格式非法，忽略并重新测量：%r", exc
                )
                return None
    return None


def _save_decisions(
    n: int, k: int, output_dtype: torch.dtype, decisions: dict[int, str]
) -> None:
    """把一条新测量结果原子写回磁盘缓存；同键旧条目被替换，其余条目原样保留。"""
    path = _probe_cache_path()
    signature = _probe_signature()
    out_dtype_str = str(output_dtype)
    entries = []
    if path.is_file():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.info(
                "W8A8_FP8_AUTO_PROBE_CACHE 现有文件不可读，整体重建：%r", exc
            )
            entries = []
    entries = [
        entry
        for entry in entries
        if not (
            entry.get("signature") == signature
            and entry.get("n") == n
            and entry.get("k") == k
            and entry.get("out_dtype") == out_dtype_str
        )
    ]
    entries.append(
        {
            "signature": signature,
            "n": n,
            "k": k,
            "out_dtype": out_dtype_str,
            "decisions": {str(m): name for m, name in decisions.items()},
        }
    )
    try:
        dump_canonical_json({"schema_version": 1, "entries": entries}, path)
    except OSError as exc:
        # 落盘失败不影响本次已经测好的 decisions（调用方仍能正常使用），只是
        # 下次进程重启要重新测——沿用软缓存的降级语义，不升级成硬错误。
        logger.info("W8A8_FP8_AUTO_PROBE_CACHE 写入失败，本次测量结果不落盘：%r", exc)


def _time_gemm_ms(
    fn: Callable[..., torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> float:
    for _ in range(_AUTO_PROBE_WARMUP):
        fn(a, b, a_scale, b_scale, out_dtype=out_dtype)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_AUTO_PROBE_REPEAT):
        fn(a, b, a_scale, b_scale, out_dtype=out_dtype)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / _AUTO_PROBE_REPEAT


def _measure_and_pick(n: int, k: int, output_dtype: torch.dtype) -> dict[int, str]:
    from operators.quant_fp8.pytorch import fp8_gemm_scaled_mm
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    device = torch.device("cuda")
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w_scale = torch.full((n,), 1e-2, device=device, dtype=torch.float32)
    # scaled_mm 只验证过 bf16 输出（见 operators/quant_fp8/pytorch/baseline.py 的
    # 实测缺陷记录）；模型跑在 fp16 时 auto_probe 直接不测它，全走 triton_epilogue。
    # Commit 6 实测新增：cuBLASLt 还要求 K、N 都整除 16，不满足时 scaled_mm 会直接
    # 抛错（同一文件记录），auto_probe 必须提前判掉，不能让测量本身崩溃。
    scaled_mm_eligible = (
        output_dtype is torch.bfloat16 and k % 16 == 0 and n % 16 == 0
    )

    decisions: dict[int, str] = {}
    for m in _AUTO_PROBE_M_POINTS:
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        a_scale = torch.full((m,), 1e-2, device=device, dtype=torch.float32)
        triton_ms = _time_gemm_ms(
            fp8_gemm_triton_epilogue, a, w, a_scale, w_scale, output_dtype
        )
        if scaled_mm_eligible:
            scaled_ms = _time_gemm_ms(fp8_gemm_scaled_mm, a, w, a_scale, w_scale, output_dtype)
            decisions[m] = "scaled_mm" if scaled_ms < triton_ms else "triton_epilogue"
        else:
            decisions[m] = "triton_epilogue"
    logger.info(
        "W8A8_FP8_AUTO_PROBE N=%d K=%d out_dtype=%s decisions=%s",
        n, k, output_dtype, decisions,
    )
    return decisions


def _bucket_for_m(m: int) -> int:
    for point in _AUTO_PROBE_M_POINTS:
        if m <= point:
            return point
    return _AUTO_PROBE_M_POINTS[-1]


def _auto_probe_backend(n: int, k: int, output_dtype: torch.dtype) -> Callable[..., torch.Tensor]:
    from operators.quant_fp8.pytorch import fp8_gemm_scaled_mm
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    key = (n, k, str(output_dtype))
    with _auto_probe_lock:
        decisions = _auto_probe_cache.get(key)
        if decisions is None:
            # 进程内缓存未命中：先查跨进程磁盘缓存（Commit 6），只有磁盘也未命中
            # 才真正重新测量并把结果落盘，避免每次进程启动都重新支付测量成本。
            decisions = _load_cached_decisions(n, k, output_dtype)
            if decisions is not None:
                logger.info(
                    "W8A8_FP8_AUTO_PROBE_CACHE_HIT N=%d K=%d out_dtype=%s decisions=%s",
                    n, k, output_dtype, decisions,
                )
            else:
                decisions = _measure_and_pick(n, k, output_dtype)
                _save_decisions(n, k, output_dtype, decisions)
            _auto_probe_cache[key] = decisions

    backends = {"scaled_mm": fp8_gemm_scaled_mm, "triton_epilogue": fp8_gemm_triton_epilogue}

    def dispatch(
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        name = decisions[_bucket_for_m(a_q.shape[0])]
        return backends[name](a_q, b_q, a_scale, b_scale, out_dtype=out_dtype)

    return dispatch
