"""T3 correctness 门禁：在最终 FP8 stack 上验证三条执行路径确实做了它们声称的事。

门禁只回答「这条路径接对了吗」，不产生任何 headline 数字。判定逻辑全部放在这里而不是
worker 里：worker 只负责跑一遍、回填真实 Config 与机制计数，「算不算通过」由纯函数决定，
因此门禁本身可以在没有 GPU 的机器上被测试。

三个 case 与各自的可证伪问题：

- `fusion`：Table 1 的两条轴（decode core × producer）都**不是**逐位等价，frontend 固定
  `cuda`（阶段 1 的 frontend 轴是逐位等价替换，已由 §4.7 与 `tests/` 守住，不再进表）。
  **decode core 轴**（`baseline`↔`core_only`、`producer_only`↔`core_producer`）改变 K 向归约
  顺序，数值契约是冻结容差（`tests/helpers/gdn_decode_core_oracle.py`、真实模型
  teacher-forced 门禁在 `tests/engine/kv_cache/e2e/test_gdn_decode_core_quality.py`）；
  **producer 融合轴**（`baseline`↔`producer_only`、`core_only`↔`core_producer`）融合尾声直接
  从 FP32 累加器量化，未融合路径先落一个 BF16 中间张量再量化，舍入本就不同
  （`.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §Commit 4-5）。core=cuda 时
  GDN decode 的 Gated RMSNorm 已在 core epilogue 内完成，其后恒为独立 per-token 量化，
  producer 开关不改变这一段；`core_only`↔`core_producer` 的差异只来自 prefill 的 GDN 尾声
  与 attention / MLP 的 producer，不能归因到 GDN decode 输出侧融合。两条轴都
  记录首处差异而不设逐 token 门禁；门禁改为「融合到底有没有接上」——producer 按模型自报的
  `producer_fusion_capability` 判定，core 按回填的 `gdn_decode_core_backend` 与模型各层的
  `gdn_decode_norm_in_core` 同时与臂定义一致（配置一致性，不是 kernel 执行证明）。数值本身由 kernel 级对拍守。
  `core_producer` 就是三张主表共用的最终 FP8 stack（`benchmark/config.py::_FUSION_ON`），
  它能跑通本身也是本 case 的结论之一。
- `prefix_host`：host 检查点层必须真的发生 capture 与 restore（计数器 > 0），且
  sync/async 两档逐 token 相同。与 `gpu_only` 的比较**只记录不设门禁**：两档恢复后
  重算的 token 数不同，归约顺序随之不同，这在 W8A8 上是已记录的数值效应（见
  `.superpowers/specs/2026-09-08-hybrid-prefix-v3a-host-checkpoint-design.md` §B.6）；
  传输本身的逐字节精确由 `tests/engine/hybrid_prefix/test_offload_transfer.py` 守。
  没有恢复发生的 seed 阶段则要求三臂完全相同——那一段不存在上述效应。
- `swap`：hybrid_swap / sync_swap 恢复必须逐 token 与 no-preempt 一致，且 checkpoint 字节分项里
  KV payload、KV scale、GDN conv、GDN recurrent 四项都 > 0。FP8 KV 的 scale 与 payload 生命周期
  一致，少搬 scale 不会报错，只会让恢复后的 KV 解出错误数值。`recompute` 与 no-preempt 的比较
  **只记录不设门禁**：它重新 prefill 走 chunk kernel、另一条请求被抢占后本请求的 decode 批结构
  也随之改变（attention split-K 按 batch 路由），逐位等价从来不是 recompute 的设计保证；
  2026-09-16 换 FLA prefill conv 后这条 trace 的低 margin token 就翻了，而 swap 两档仍逐 token 相同。

门禁不覆盖数值质量（那是 Table A 的 PPL），也不替代既有 GPU 用例；它守的是「组合起来
之后还成立吗」这一层，单点不变式仍由 `tests/` 里的用例各自守。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from benchmark.config import FUSION_ARMS, ARM_TABLES
from benchmark.orchestrator import (
    TABLE3_ARM_TO_HARNESS,
    TABLE3_DIAGNOSTIC_ARMS,
    TABLE3_RECOVERY_ARMS,
    OrchestratorError,
    arm_engine_kwargs,
    check_resolved,
)
from benchmark.summary import CELL_SCHEMA, record_in_index

CASE_FUSION = "fusion"
CASE_PREFIX = "prefix_host"
CASE_SWAP = "swap"
CASES = (CASE_FUSION, CASE_PREFIX, CASE_SWAP)

# 每个 case 借用哪张表的臂定义。门禁必须跑**表里将要跑的那些臂**，否则门禁过了也不能
# 说明正式批次那几格接对了。
CASE_ARM_TABLE = {CASE_FUSION: "table1", CASE_PREFIX: "table2", CASE_SWAP: "table3"}

CORRECTNESS_PHASE = "correctness"
VERDICT_SCHEMA = "readme-fp8-correctness/1"

# 门禁参照臂：case 内所有其它臂都与它逐 token 比较。
CASE_REFERENCE_ARM = {CASE_FUSION: "baseline", CASE_PREFIX: "gpu_only", CASE_SWAP: "no_preempt"}

# FP8 KV 的一次 checkpoint 必须搬走的四类字节。缺任何一类都说明有一段状态没被搬。
CHECKPOINT_BYTE_PARTS = ("kv_payload", "kv_scale", "gdn_conv", "gdn_recurrent")

# GDN frontend 轴的配对：这条轴是逐位等价替换，两侧必须逐 token 相同。
# Table 1 没有逐位等价的轴：frontend 已固定 cuda，core 与 producer 都只记录首处差异。
FUSION_BITEXACT_PAIRS: tuple[tuple[str, str], ...] = ()
# producer 融合轴的配对：舍入本就不同，只记录首处差异。
FUSION_TOLERANCE_PAIRS = (("baseline", "core_only"), ("baseline", "producer_only"),
                          ("producer_only", "core_producer"), ("core_only", "core_producer"))
# 开了 producer 融合的臂必须真的接上这两处；Qwen3.5 只有它们接了 CUDA FP8 producer。
PRODUCER_FUSION_SITES = ("gdn_norm_out_proj", "o_proj")


class CorrectnessError(RuntimeError):
    """门禁配置或落盘不自洽。与「门禁未通过」不同：那是结论，这是执行本身出了问题。"""


Worker = Callable[[dict], dict]


@dataclass(frozen=True, slots=True)
class CorrectnessSpec:
    """一次门禁运行的完整执行意图。与冻结配置同源，但只含 correctness 需要的部分。"""

    batch_id: str
    models: dict[str, str]
    cases: dict[str, dict[str, Any]]

    def case(self, name: str) -> dict[str, Any]:
        if name not in self.cases:
            raise CorrectnessError(f"correctness 配置缺少 case {name!r}；已有：{sorted(self.cases)}")
        return self.cases[name]


def load_config(path: Path | str) -> tuple[CorrectnessSpec, str]:
    """读入门禁配置并返回 (spec, 指纹)。指纹是整份文件的 sha256，与冻结配置同一口径。"""
    from benchmark.orchestrator import _reject_placeholders

    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    missing = [key for key in ("batch_id", "models", "correctness") if key not in payload]
    if missing:
        raise CorrectnessError(f"门禁配置缺字段 {missing}：{path}")
    _reject_placeholders(payload)
    models = {}
    for key, model_path in payload["models"].items():
        resolved = Path(model_path).expanduser()
        if not resolved.is_dir():
            raise CorrectnessError(f"门禁配置的模型路径不存在：{key}={model_path}")
        models[key] = str(resolved)
    unknown = sorted(set(payload["correctness"]) - set(CASES))
    if unknown:
        raise CorrectnessError(f"未知 correctness case：{unknown}；可用：{list(CASES)}")
    spec = CorrectnessSpec(batch_id=payload["batch_id"], models=models,
                           cases=dict(payload["correctness"]))
    return spec, sha256(raw).hexdigest()


def case_engine_kwargs(spec: CorrectnessSpec, case: str, arm: str) -> tuple[str, dict[str, Any]]:
    """门禁里某一臂的 (模型路径, engine kwargs)。合并顺序与正式批次完全一致。"""
    settings = spec.case(case)
    overrides = {**settings.get("engine_overrides", {}),
                 **settings.get("engine_overrides_by_arm", {}).get(arm, {})}
    table = CASE_ARM_TABLE[case]
    try:
        return arm_engine_kwargs(table, arm, models=spec.models, overrides=overrides)
    except OrchestratorError as exc:
        raise CorrectnessError(str(exc)) from exc


def case_arms(case: str) -> tuple[str, ...]:
    arms = tuple(ARM_TABLES[CASE_ARM_TABLE[case]])
    if case == CASE_SWAP:
        # swap 的诊断档（同步 swap）同样进门禁：它与异步档共用同一条恢复数据通路，
        # 一致性出问题时两档一起错，只比异步档反而看不出来。
        return arms + tuple(TABLE3_DIAGNOSTIC_ARMS.values())
    return arms


# --- 判定（纯函数，无 GPU、无 IO） ----------------------------------------------


def _token_ids(cell: dict) -> list[list[int]] | None:
    ids = cell.get("observation", {}).get("output_token_ids")
    return ids if isinstance(ids, list) else None


def _first_divergence(left: list[list[int]], right: list[list[int]]) -> dict | None:
    """给出第一处不同的位置。只说"不一致"无法区分"接错了"和"少生成了一个 token"。"""
    if len(left) != len(right):
        return {"reason": "request_count", "left": len(left), "right": len(right)}
    for index, (a, b) in enumerate(zip(left, right)):
        if a == b:
            continue
        for position, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return {"reason": "token", "request": index, "position": position,
                        "left": x, "right": y}
        return {"reason": "length", "request": index, "left": len(a), "right": len(b)}
    return None


def _identity_failures(cells: dict[str, dict], reference: str, arms, key: str) -> list[str]:
    """逐 token 比较：参照臂缺席时判不通过，而不是"跳过比较"。"""
    failures: list[str] = []
    base = cells.get(reference)
    if base is None or base.get("status") != "ok":
        return [f"参照臂 {reference} 没有可用结果，无法做逐 token 比较"]
    base_value = base.get("observation", {}).get(key)
    for arm in arms:
        if arm == reference:
            continue
        cell = cells.get(arm)
        if cell is None or cell.get("status") != "ok":
            continue  # 失败臂已由 _status_failures 报告，不重复计一次
        if cell.get("observation", {}).get(key) == base_value:
            continue
        detail = ""
        left, right = _token_ids(base), _token_ids(cell)
        if left is not None and right is not None:
            detail = f"，首处差异 {_first_divergence(left, right)}"
        failures.append(f"{arm} 与 {reference} 的 {key} 不一致{detail}")
    return failures


def _status_failures(case: str, cells: dict[str, dict], arms) -> list[str]:
    failures = []
    for arm in arms:
        cell = cells.get(arm)
        if cell is None:
            failures.append(f"{case}/{arm} 缺结果")
        elif cell.get("status") != "ok":
            failures.append(f"{case}/{arm} 未跑通：{cell.get('error') or cell.get('status')!r}")
    return failures


def _pair_difference(cells: dict[str, dict], left: str, right: str, key: str) -> dict | None:
    """两臂在 `key` 上的差异；两侧都跑通且相同时返回 None。"""
    a, b = cells.get(left), cells.get(right)
    if a is None or b is None or a.get("status") != "ok" or b.get("status") != "ok":
        return {"reason": "missing_arm", "left": left, "right": right}
    if a["observation"].get(key) == b["observation"].get(key):
        return None
    ids_a, ids_b = _token_ids(a), _token_ids(b)
    detail = _first_divergence(ids_a, ids_b) if ids_a is not None and ids_b is not None else None
    return {"reason": "differs", "left": left, "right": right, "first_divergence": detail}


def evaluate_fusion(cells: dict[str, dict]) -> dict:
    arms = case_arms(CASE_FUSION)
    failures = _status_failures(CASE_FUSION, cells, arms)
    notes: list[str] = []

    for left, right in FUSION_BITEXACT_PAIRS:
        difference = _pair_difference(cells, left, right, "output_sha256")
        if difference is None or difference["reason"] == "missing_arm":
            continue  # 缺臂已由 _status_failures 报告
        failures.append(
            f"逐位等价轴 {left}↔{right} 逐 token 不一致：{difference['first_divergence']}"
        )

    for arm in arms:
        cell = cells.get(arm)
        if cell is None or cell.get("status") != "ok":
            continue
        resolved = cell.get("resolved_config", {})
        # core 轴的「接上了吗」：回填的 core backend 必须与臂定义一致，frontend 必须是 cuda。
        wanted_core = FUSION_ARMS[arm]["gdn_decode_core_backend"]
        if resolved.get("gdn_decode_core_backend") != wanted_core:
            failures.append(
                f"{arm} 的 decode core 回填为 {resolved.get('gdn_decode_core_backend')!r}，臂定义要求 {wanted_core!r}"
            )
        if resolved.get("gdn_decode_frontend_backend") != "cuda":
            failures.append(f"{arm} 的 GDN frontend 回填为 {resolved.get('gdn_decode_frontend_backend')!r}，Table 1 固定 cuda")
        wanted = bool(resolved.get("w8a8_producer_fusion"))
        capability = cell["observation"].get("producer_fusion_capability")
        if capability is None:
            failures.append(f"{arm} 没有回报 producer_fusion_capability，无法判断融合是否真的接上")
            continue
        actual = {site: bool(capability.get(site)) for site in PRODUCER_FUSION_SITES}
        if any(value != wanted for value in actual.values()):
            failures.append(
                f"{arm} 的 producer 融合接线与配置不符：期望 {wanted}，实际 {actual}；"
                "把开关当能力上报会让一整行消融变成同一条路径"
            )
        # 路径配置一致性检查：gdn_decode_norm_in_core 由各层 decode_core_backend 推出，不证明
        # GatedNorm 变体 kernel 真的执行过；那一点由调用路径回归测试或 kernel trace 守。
        in_core = bool(capability.get("gdn_decode_norm_in_core"))
        if in_core != (wanted_core == "cuda"):
            failures.append(
                f"{arm} 的 GDN decode Gated RMSNorm 位置与臂定义不符：core={wanted_core!r}，"
                f"gdn_decode_norm_in_core={in_core}"
            )

    for left, right in FUSION_TOLERANCE_PAIRS:
        difference = _pair_difference(cells, left, right, "output_sha256")
        axis = "decode core 轴" if FUSION_ARMS[left]["w8a8_producer_fusion"] == FUSION_ARMS[right]["w8a8_producer_fusion"] else "producer 融合轴"
        if difference is None:
            notes.append(f"{axis} {left}↔{right} 逐 token 相同")
        elif difference["reason"] == "differs":
            notes.append(
                f"{axis} {left}↔{right} 首处差异 {difference['first_divergence']}"
                "（两条轴都不是逐位等价：core 改变 K 向归约顺序，producer 融合尾声从 FP32 累加器量化）"
            )
    return {"case": CASE_FUSION, "failures": failures, "notes": notes}


def evaluate_prefix_host(cells: dict[str, dict]) -> dict:
    arms = case_arms(CASE_PREFIX)
    failures = _status_failures(CASE_PREFIX, cells, arms)
    notes: list[str] = []

    for arm in arms:
        cell = cells.get(arm)
        if cell is None or cell.get("status") != "ok":
            continue
        host = cell.get("observation", {}).get("host_delta") or {}
        restored = int(host.get("restored_blocks", 0))
        hits = int(host.get("hits", 0))
        if arm == "gpu_only":
            # gpu_only 声明 host_bytes=0：它一旦出现恢复，说明表级预算把这一档也开成
            # 了 host 层，Table 2 的"是否有 host 层"这个轴就不存在了。
            if restored or hits:
                failures.append(f"gpu_only 不该有 host 恢复，实际 hits={hits} restored_blocks={restored}")
            continue
        if hits <= 0 or restored <= 0:
            failures.append(
                f"{arm} 的 host 检查点机制没有触发：hits={hits} restored_blocks={restored}；"
                "这一档没有恢复发生时，它与 gpu_only 的差只是纯写入税"
            )

    # 只改传输是同步还是异步，重算长度与批组成都不变，因此这一对必须逐 token 相同。
    failures += _identity_failures(cells, "host_sync", ("host_async",), "revisit_sha256")
    # seed 阶段没有任何恢复，三臂算的是同一件事，允许差异就等于放过 host 层扰动了计算。
    failures += _identity_failures(cells, CASE_REFERENCE_ARM[CASE_PREFIX], arms, "seed_sha256")

    base = cells.get("gpu_only", {}).get("observation", {}).get("revisit_sha256")
    for arm in ("host_sync", "host_async"):
        cell = cells.get(arm)
        if cell is None or cell.get("status") != "ok" or base is None:
            continue
        same = cell["observation"].get("revisit_sha256") == base
        notes.append(
            f"{arm} 与 gpu_only 的 revisit 输出{'相同' if same else '不同'}"
            + ("" if same else "（已知数值效应：恢复后重算的 token 数不同 → 归约顺序不同，"
                              "见 host checkpoint spec §B.6；传输逐字节精确由 "
                              "tests/engine/hybrid_prefix/test_offload_transfer.py 守）")
        )
    return {"case": CASE_PREFIX, "failures": failures, "notes": notes}


def evaluate_swap(cells: dict[str, dict]) -> dict:
    arms = case_arms(CASE_SWAP)
    failures = _status_failures(CASE_SWAP, cells, arms)
    notes: list[str] = []
    reference = CASE_REFERENCE_ARM[CASE_SWAP]
    gated_arms = tuple(arm for arm in arms if arm != "recompute")
    failures += _identity_failures(cells, reference, gated_arms, "output_sha256")
    # recompute 只记录（见模块 docstring）：它不是 checkpoint 恢复，而是重新 prefill。
    base = cells.get(reference)
    recompute = cells.get("recompute")
    if base is not None and base.get("status") == "ok" and recompute is not None and recompute.get("status") == "ok":
        same = recompute["observation"].get("output_sha256") == base["observation"].get("output_sha256")
        detail = ""
        left, right = _token_ids(base), _token_ids(recompute)
        if not same and left is not None and right is not None:
            detail = f"，首处差异 {_first_divergence(left, right)}"
        notes.append(
            f"recompute 与 {reference} 的输出{'相同' if same else '不同'}{detail}"
            + ("" if same else "（已知数值效应：重新 prefill 走 chunk kernel、抢占改变 decode 批结构；"
                              "逐 token 门禁只对 hybrid_swap / sync_swap 生效）")
        )

    for arm in arms:
        cell = cells.get(arm)
        if cell is None or cell.get("status") != "ok":
            continue
        observation = cell["observation"]
        if arm == CASE_REFERENCE_ARM[CASE_SWAP]:
            if observation.get("preemptions"):
                failures.append(f"{arm} 是无抢占参照，却记录到 {observation['preemptions']} 次抢占")
            continue
        if not observation.get("events_fired"):
            failures.append(f"{arm} 没有触发抢占事件，这一档什么都没验证到")
        for counter in ("swap_failures", "swap_overflow_recompute"):
            value = int(observation.get(counter, 0) or 0)
            if value:
                failures.append(f"{arm} 的 {counter}={value}；恢复没有走到目标路径")
        if arm in ("hybrid_swap", "sync_swap"):
            parts = observation.get("checkpoint_bytes") or {}
            missing = [name for name in CHECKPOINT_BYTE_PARTS if int(parts.get(name, 0) or 0) <= 0]
            if missing:
                failures.append(
                    f"{arm} 的 checkpoint 字节分项 {missing} 为 0；FP8 KV 的 payload 与 scale、"
                    "GDN conv 与 recurrent 必须一起搬走，少搬不会报错只会解出错误数值"
                )
            else:
                notes.append(f"{arm} 每次 checkpoint 搬运 "
                             + "、".join(f"{name}={parts[name]:,}" for name in CHECKPOINT_BYTE_PARTS))
        idle = int(observation.get("idle_poll_steps", 0) or 0)
        if idle:
            notes.append(f"{arm} 有 {idle} 个空转 step（无 token 执行），恢复期间没有可重叠的计算")
    return {"case": CASE_SWAP, "failures": failures, "notes": notes}


_EVALUATORS = {
    CASE_FUSION: evaluate_fusion,
    CASE_PREFIX: evaluate_prefix_host,
    CASE_SWAP: evaluate_swap,
}


def evaluate(case: str, cells: dict[str, dict]) -> dict:
    if case not in _EVALUATORS:
        raise CorrectnessError(f"未知 case {case!r}；可用：{list(CASES)}")
    result = _EVALUATORS[case](cells)
    result["passed"] = not result["failures"]
    result["arms"] = sorted(cells)
    return result


def verdict(case_results: list[dict], *, required_cases: tuple[str, ...] = CASES) -> dict:
    """汇总各 case；缺少必需 case 也是失败，不能把一次局部复测写成整体通过。"""
    by_case = {result["case"]: result for result in case_results}
    if len(by_case) != len(case_results):
        raise CorrectnessError("correctness 判定包含重复 case")
    missing = [case for case in required_cases if case not in by_case]
    failures = [f"{result['case']}: {failure}"
                for result in case_results for failure in result["failures"]]
    failures.extend(f"{case}: 缺少必需 case 的完整结果" for case in missing)
    return {
        "schema": VERDICT_SCHEMA,
        "cases": {case: by_case[case] for case in required_cases if case in by_case},
        "failures": failures,
        "passed": not failures,
    }


def render_verdict(payload: dict) -> str:
    lines = ["## correctness 门禁", ""]
    for case, result in payload["cases"].items():
        lines.append(f"- **{case}**：{'通过' if result['passed'] else '未通过'}"
                     f"（臂 {', '.join(result['arms'])}）")
        for failure in result["failures"]:
            lines.append(f"  - 未通过：{failure}")
        for note in result["notes"]:
            lines.append(f"  - 记录：{note}")
    lines += ["", f"整体：{'通过' if payload['passed'] else '未通过'}"]
    return "\n".join(lines)


# --- 执行与落盘 ----------------------------------------------------------------


def _cell_document(spec: CorrectnessSpec, case: str, arm: str, *, status: str,
                   observation: dict, resolved: dict, requested: dict, workload: dict,
                   fingerprint: str, error: str = "", stdout: str = "", stderr: str = "",
                   compile_mode: dict | None = None) -> dict:
    return {
        "schema": CELL_SCHEMA, "batch_id": spec.batch_id, "phase": CORRECTNESS_PHASE,
        "table": case, "arm": arm, "group": 0, "concurrency": 0, "seed": 0,
        "status": status, "observation": observation, "resolved_config": resolved,
        # 门禁也要答得出「在哪种 compile 环境下过的」：入口不经 pytest 运行，
        # 进程环境与 `tests/conftest.py` 的 setdefault 取值并不相同。
        "compile_mode": dict(compile_mode or {}),
        "requested_engine_kwargs": requested, "workload": workload,
        "stdout": stdout, "stderr": stderr, "error": error,
        "frozen_fingerprint": fingerprint,
    }


def write_case_cell(cell: dict, *, out_dir: Path | str, artifact_path: Path | str | None,
                    dataset_fingerprint: str = "") -> Path:
    """门禁结果也走 protocol：没有 manifest 的运行事后答不出是哪块卡、哪个 revision。"""
    from tests.benchmarks.protocol import write_result_document

    root = Path(out_dir) / CORRECTNESS_PHASE
    cell_dir = root / cell["table"] / cell["arm"]
    cell_dir.mkdir(parents=True, exist_ok=True)
    result_path = cell_dir / "result.json"
    write_result_document(
        result_path, cell,
        config={"batch_id": cell["batch_id"], "phase": CORRECTNESS_PHASE,
                "case": cell["table"], "arm": cell["arm"], "seed": cell["seed"],
                "frozen_fingerprint": cell["frozen_fingerprint"],
                "engine_kwargs": cell["requested_engine_kwargs"], "workload": cell["workload"]},
        artifact_path=artifact_path,
        dataset_fingerprint=dataset_fingerprint,
        warmup=int(cell["workload"].get("warmup_passes", 0)),
        repeats=1,
    )
    record_in_index(out_dir, result_path, phase=CORRECTNESS_PHASE,
                    frozen_fingerprint=cell["frozen_fingerprint"])
    return result_path


def _artifact_for(model_path: str) -> str | None:
    return model_path if (Path(model_path) / "artifact_manifest.json").is_file() else None


def run_case(spec: CorrectnessSpec, case: str, *, out_dir: Path | str, fingerprint: str,
             worker: Worker) -> dict[str, dict]:
    """跑一个 case 的所有臂并落盘，返回 arm → cell。

    swap 按 recovery 分两次 worker 调用（一次引擎跑同 recovery 下的两档），其余 case
    一臂一次调用。两种形态都在这里收敛成同一个 arm → cell 字典，判定不必关心它们的差别。
    """
    settings = spec.case(case)
    workload = {k: v for k, v in settings.items()
                if k not in ("engine_overrides", "engine_overrides_by_arm")}
    cells: dict[str, dict] = {}
    models: dict[str, str] = {}
    fingerprints: dict[str, str] = {}

    if case == CASE_SWAP:
        harness_to_arm = {code: arm for arm, code in TABLE3_ARM_TO_HARNESS.items()}
        harness_to_arm.update(TABLE3_DIAGNOSTIC_ARMS)
        for recovery, harness_arms in TABLE3_RECOVERY_ARMS.items():
            arm_for_kwargs = "recompute" if recovery == "recompute" else "hybrid_swap"
            model_path, kwargs = case_engine_kwargs(spec, case, arm_for_kwargs)
            payload = {"batch_id": spec.batch_id, "case": case, "recovery": recovery,
                       "harness_arms": list(harness_arms), "model_path": model_path,
                       "engine_kwargs": kwargs, "workload": dict(workload)}
            result = worker(payload)
            resolved = dict(result.get("resolved_config", {}))
            compile_mode = dict(result.get("compile_mode", {}))
            dataset_fingerprint = str(result.get("dataset_fingerprint", ""))
            if result.get("status") == "ok":
                check_resolved(f"{case}/{recovery}", kwargs, resolved)
            for harness_arm in harness_arms:
                arm = harness_to_arm[harness_arm]
                models[arm] = model_path
                fingerprints[arm] = dataset_fingerprint
                harness_cell = next((c for c in result.get("cells", ())
                                     if c.get("arm") == harness_arm), None)
                if result.get("status") != "ok" or harness_cell is None \
                        or harness_cell.get("status") != "ok":
                    cells[arm] = _cell_document(
                        spec, case, arm, status="error", observation={}, resolved=resolved,
                        requested=kwargs, workload=dict(workload), fingerprint=fingerprint,
                        error=str((harness_cell or {}).get("status")
                                  or result.get("error") or "missing_arm"),
                        stdout=result.get("stdout", ""), stderr=result.get("stderr", ""),
                        compile_mode=compile_mode)
                else:
                    cells[arm] = _cell_document(
                        spec, case, arm, status="ok",
                        observation=_swap_observation(harness_cell),
                        resolved={**resolved, "num_kvcache_blocks": harness_cell["kv_blocks"]},
                        requested=kwargs, workload=dict(workload), fingerprint=fingerprint,
                        stdout=result.get("stdout", ""), stderr=result.get("stderr", ""),
                        compile_mode=compile_mode)
    else:
        for arm in case_arms(case):
            model_path, kwargs = case_engine_kwargs(spec, case, arm)
            models[arm] = model_path
            payload = {"batch_id": spec.batch_id, "case": case, "arm": arm,
                       "model_path": model_path, "engine_kwargs": kwargs,
                       "workload": dict(workload)}
            result = worker(payload)
            resolved = dict(result.get("resolved_config", {}))
            status = result.get("status", "error")
            if status == "ok":
                check_resolved(f"{case}/{arm}", kwargs, resolved)
            fingerprints[arm] = result.get("dataset_fingerprint", "")
            cells[arm] = _cell_document(
                spec, case, arm, status=status,
                observation=dict(result.get("observation", {})), resolved=resolved,
                requested=kwargs, workload=dict(workload), fingerprint=fingerprint,
                error=result.get("error", ""), stdout=result.get("stdout", ""),
                stderr=result.get("stderr", ""),
                compile_mode=dict(result.get("compile_mode", {})))

    for arm, cell in cells.items():
        write_case_cell(cell, out_dir=out_dir, artifact_path=_artifact_for(models[arm]),
                        dataset_fingerprint=fingerprints.get(arm, ""))
    return cells


def _swap_observation(harness_cell: dict) -> dict:
    """从 hybrid_swap harness 的一档里取门禁需要的证据。

    `checkpoint_bytes` 取自引擎的 `HybridSwapManager.checkpoint_bytes()`，是这次抢占
    真正搬运的分项字节数，不是按几何算出来的理论值。
    """
    events = [event for event in harness_cell.get("events", ())]
    parts: dict[str, int] = {}
    for event in events:
        if event.get("checkpoint_bytes"):
            parts = dict(event["checkpoint_bytes"])
            break
    stats = harness_cell.get("stats", {})
    return {
        "output_sha256": [request["output_sha256"] for request in harness_cell.get("requests", ())],
        "output_token_ids": [request["output_token_ids"] for request in harness_cell.get("requests", ())],
        "events_fired": len(events),
        "event_kinds": sorted({event.get("kind") for event in events if event.get("kind")}),
        "checkpoint_bytes": parts,
        "preemptions": stats.get("preemptions", 0),
        "swap_failures": stats.get("swap_failures", 0),
        "swap_overflow_recompute": stats.get("swap_overflow_recompute", 0),
        "recomputed_prefill_tokens": stats.get("recomputed_prefill_tokens", 0),
        "idle_poll_steps": harness_cell.get("idle_poll_steps", 0),
        "kv_blocks": harness_cell.get("kv_blocks"),
    }


def evaluate_gate_directory(spec: CorrectnessSpec, *, out_dir: Path | str,
                            fingerprint: str) -> dict:
    """从已落盘 cell 重算完整门禁；局部复测不得覆盖成“整体通过”。"""
    from benchmark.summary import load_cells

    persisted = load_cells(out_dir, phase=CORRECTNESS_PHASE)
    for cell in persisted:
        if cell.get("batch_id") != spec.batch_id:
            raise CorrectnessError(
                f"门禁目录混入其它批次：期望 {spec.batch_id!r}，实际 {cell.get('batch_id')!r}"
            )
        if cell.get("frozen_fingerprint") != fingerprint:
            raise CorrectnessError(
                f"门禁目录混入其它配置指纹：{cell.get('frozen_fingerprint')!r}"
            )
    results = []
    for case in spec.cases:
        cells = {cell["arm"]: cell for cell in persisted if cell.get("table") == case}
        results.append(evaluate(case, cells))
    payload = verdict(results, required_cases=tuple(spec.cases))
    payload["batch_id"] = spec.batch_id
    payload["config_fingerprint"] = fingerprint
    return payload


def run_gate(spec: CorrectnessSpec, *, out_dir: Path | str, fingerprint: str,
             worker: Worker, cases: tuple[str, ...] = CASES) -> dict:
    """顺序复测所选 case，再从目录重算整份门禁；GPU case 之间不并行。"""
    for case in cases:
        run_case(spec, case, out_dir=out_dir, fingerprint=fingerprint, worker=worker)
    return evaluate_gate_directory(spec, out_dir=out_dir, fingerprint=fingerprint)


# --- 真实 worker ---------------------------------------------------------------


def subprocess_worker(payload: dict, *, workdir: Path | str) -> dict:
    """每臂一个刚启动的子进程：同进程串行建两个引擎会带进 allocator 与 autotune 状态。"""
    from benchmark.orchestrator import _swap_worker

    case = payload["case"]
    try:
        if case == CASE_SWAP:
            return _swap_worker(payload, Path(workdir) / payload["recovery"])
        return _greedy_worker(payload, Path(workdir) / payload["arm"])
    except (RuntimeError, OSError, KeyError) as exc:
        return {"status": "error", "observation": {}, "resolved_config": {},
                "stdout": "", "stderr": str(exc), "error": f"worker_failed: {exc!r}"}


def _greedy_worker(payload: dict, workdir: Path | str) -> dict:
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    engine_kwargs = payload["engine_kwargs"]
    request = WorkerRequest(
        operation="readme_fp8_correctness",
        model_path=payload["model_path"],
        quantization=engine_kwargs.get("quantization"),
        kvcache_dtype=engine_kwargs.get("kvcache_dtype", "fp16"),
        config=payload,
    )
    return run_worker(request, str(workdir))


__all__ = [
    "CASES", "CASE_FUSION", "CASE_PREFIX", "CASE_SWAP", "CORRECTNESS_PHASE",
    "CorrectnessError", "CorrectnessSpec", "case_arms", "case_engine_kwargs",
    "evaluate", "evaluate_gate_directory", "load_config", "render_verdict", "run_case", "run_gate",
    "subprocess_worker", "verdict",
]
