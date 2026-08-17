"""论文实验的 GPU 运行层：同一条请求列表、离线批驱动、三档策略轮转。

与 ``bench_prefix_cache`` 的分工
--------------------------------
``bench_prefix_cache`` 跑的是本仓库自己构造的合成 trace（``prefix_trace``），驱动是
**开环**（按到达时刻表加压），量的是 serving 形态下的替换策略价值。

本模块跑的是**论文的 workload 与论文的驱动**：请求来自 ``paper_workloads`` 复刻的
作者采样链，驱动是离线批（默认 batch=1、每请求输出 1 token，见
``steploop.run_offline_batches``）。论文用这个设置把排队与 decode 干扰一起排除，
剩下的 TTFT 差异只能来自每请求实际要算多少 prefill。两者的 TTFT 起点定义不同，
结果**不可混表**。

复用而不是重写：探针（``_ServingProbe`` / ``_PolicyDecisionProbe`` / ``_PrefixHitProbe``）、
命中与 prefill 记账（``hit_capture`` / ``prefill_accounting``）、单格与配对校验
（``cell_is_valid`` / ``pairing_mismatch``）、汇总（``compare_policies`` /
``classify_comparison``）、落盘（``protocol.write_result_document``）全部走既有实现。

oracle 的口径差异
-----------------
``prefix_trace.oracle_reuse_tokens`` 假定 prompt 恒为块整数倍（合成 trace 就是这么造的），
于是用 ``hashes[:-1]`` 表示"尾块不参与共享"。论文的 prompt 是真实文本，**长度不对齐**，
此时最后一个**完整**块是可共享的，砍掉它会让 oracle 系统性偏低一整块。因此这里另写
:func:`paper_oracle_reuse_tokens`，候选块数按 ``can_allocate`` 的实际循环上界
``ceil(L / bs) - 1`` 取，而不是按块哈希条数减一。哈希本身仍复用
``prefix_trace.closed_block_hashes``（它直接调 ``BlockManager.compute_hash``）。
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.benchmarks.prefix_trace import closed_block_hashes

__all__ = [
    "PAPER_POLICIES",
    "op_paper_cell_group",
    "paper_oracle_reuse_tokens",
    "paper_request_fingerprint",
    "paper_working_set_blocks",
    "run_paper_group",
    "shareable_block_count",
]

#: 论文实验脚本的 `evictor_types=(LRU ARC DBL)`（`wikiqa_dist_test.sh:14`）在本仓库的
#: 对应物。DBL 不是本项目的生产策略，只在作者参照层存在，因此 GPU 侧只跑这三档，
#: 并保留 `legacy` 作为本项目自己的回归基线。
PAPER_POLICIES = ("legacy", "lru", "arc")


def shareable_block_count(num_tokens: int, block_size: int) -> int:
    """一条 prompt 里可被后续请求前缀命中的块数。

    与 ``BlockManager.can_allocate`` 的循环上界逐字对齐：它遍历
    ``range(seq.num_blocks - 1)``，其中 ``num_blocks = ceil(L / bs)``。因此

    - ``L`` 是块整数倍时，最后一个完整块被排除（它可能继续追加 token）；
    - ``L`` 不对齐时，被排除的是那个**未封闭尾块**，全部完整块都可共享。

    合成 trace 恒对齐，两种情形在那里没有区别；论文的真实文本不对齐，差一整块。
    """
    if num_tokens <= 0:
        return 0
    return max(0, math.ceil(num_tokens / block_size) - 1)


def paper_oracle_reuse_tokens(prompts: "Sequence[Sequence[int]]", block_size: int) -> list[int]:
    """无限大 cache 下每条请求最多能复用的整块 prefix token 数。

    与引擎语义逐条对齐：链式哈希、首次失配即断链、只有**更早到达**的请求写下的块
    才可能命中、可共享块数按 :func:`shareable_block_count` 取。

    注册侧用全部完整块（``hash_blocks`` 就是这么注册的），命中侧只看可共享的那些——
    两者不是同一个集合，混用会让 oracle 偏高或偏低一整块。
    """
    registered: set[int] = set()
    result: list[int] = []
    for token_ids in prompts:
        hashes = closed_block_hashes(token_ids, block_size)
        candidates = min(shareable_block_count(len(token_ids), block_size), len(hashes))
        hit_blocks = 0
        for h in hashes[:candidates]:
            if h not in registered:
                break
            hit_blocks += 1
        result.append(hit_blocks * block_size)
        registered.update(hashes)
    return result


def paper_working_set_blocks(prompts: "Sequence[Sequence[int]]", block_size: int) -> int:
    """互不相同的可缓存块数，即前缀工作集。与实际 KV 块数一起报，读者才能还原压力。"""
    distinct: set[int] = set()
    for token_ids in prompts:
        distinct.update(closed_block_hashes(token_ids, block_size))
    return len(distinct)


def paper_request_fingerprint(prompts: "Sequence[Sequence[int]]") -> str:
    """已 tokenize 的请求列表指纹，证明各档策略跑的是同一批 token。

    与 ``paper_workloads.fingerprint_prompts``（文本层）分开：tokenizer 或其选项换了,
    文本指纹不变而 token 流已经变了，而缓存行为只取决于后者。
    """
    digest = hashlib.sha256()
    for token_ids in prompts:
        digest.update(",".join(map(str, token_ids)).encode())
        digest.update(b";")
    return digest.hexdigest()[:16]


# --- 子进程 op -----------------------------------------------------------------


def op_paper_cell_group(req) -> dict:
    """子进程：一套 workload 下的**全部** policy，共用一个引擎与一份请求列表。

    刻意是"一组一进程"而不是"一格一进程"，理由与 ``op_prefix_cache_group`` 相同：
    ``num_kvcache_blocks`` 由 ModelRunner 按实测显存无条件覆盖 config 值，进程之间会漂，
    而策略之间不等容量就不得配对。同进程轮转让容量在物理上就是同一块 KV payload。

    附带效果：Triton autotune 的 warmup 收敛成全组一次且发生在任何计时之前。

    代价是策略之间存在执行顺序（分配器状态、GPU 时钟）。机制量——命中、丢失、实测
    prefill token——是确定性的，不受顺序影响；**延迟量受影响，因此 TTFT 的定量结论
    必须走独立的 AB/BA 配对重复**，不能只读本函数一次输出的排序。

    ``config`` 需要的键：``policies``、``prompts``（文本列表）、``batch_size``、
    ``output_tokens``、``warmup_requests``、``engine_kwargs``、``workload``、
    ``request_list_fields``（``PaperRequestList.manifest_fields()`` 的输出）。
    """
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.bench_prefix_cache import hit_capture, prefill_accounting
    from tests.benchmarks.bench_serving import _CELL_ERRORS, _ServingProbe
    from tests.benchmarks.steploop import percentile, run_offline_batches, warmup_shapes

    cfg = req.config
    policies = list(cfg["policies"])
    prompts: list[str] = list(cfg["prompts"])
    batch_size = int(cfg.get("batch_size", 1))
    output_tokens = int(cfg.get("output_tokens", 1))
    warmup_requests = int(cfg.get("warmup_requests", 0))
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    llm = LLM(req.model_path, quantization=req.quantization, kvcache_dtype=req.kvcache_dtype, **cfg["engine_kwargs"])
    block_size = llm.config.kvcache_block_size

    # 一次性 tokenize：oracle、工作集与指纹都建立在 token 流上，而各档策略必须共用
    # 同一份。**必须走引擎自己那条路径**（`LLMEngine.add_request` 里的
    # `self.tokenizer.encode(prompt)`）：换一种调用方式就可能差一个特殊 token，
    # 而块边界按 16 对齐，差一个 token 就会让整条链的哈希全部错位，oracle 随之失真。
    # **不加 chat template、不 padding、不按块边界对齐**——真实 token 边界差异
    # 本身属于实验（§11.5）。
    token_ids = [llm.tokenizer.encode(p) for p in prompts]
    oracle = paper_oracle_reuse_tokens(token_ids, block_size)
    capacity = {
        "kv_blocks": llm.config.num_kvcache_blocks,
        "kvcache_block_size": block_size,
        "kv_capacity_tokens": llm.config.num_kvcache_blocks * block_size,
        "max_model_len": llm.config.max_model_len,
        "working_set_blocks": paper_working_set_blocks(token_ids, block_size),
        "num_requests_submitted": len(prompts),
        "total_prompt_tokens": sum(len(t) for t in token_ids),
        "max_prompt_tokens": max((len(t) for t in token_ids), default=0),
        "trace_fingerprint": paper_request_fingerprint(token_ids),
        "oracle_reuse_tokens_total": sum(oracle),
    }
    # 压力 = 工作集块数 / 实际 KV 块数。本机拧不动 num_kvcache_blocks（§11.5），
    # 因此它是读出来的结果而不是设定的自变量，必须与两个块数一起报。
    capacity["pressure"] = (
        capacity["working_set_blocks"] / capacity["kv_blocks"] if capacity["kv_blocks"] else None
    )
    # 超长请求装不下就整组判废并保留失败记录，不静默截断（§11.5）
    if capacity["max_prompt_tokens"] > llm.config.max_model_len:
        return {
            "capacity": capacity,
            "rows": [
                {
                    "policy": policy,
                    "workload": cfg["workload"],
                    **capacity,
                    "status": (
                        f"prompt_too_long:{capacity['max_prompt_tokens']}>"
                        f"{llm.config.max_model_len}"
                    ),
                }
                for policy in policies
            ],
        }

    warmup_shapes(
        llm,
        lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
        prompt_len=min(capacity["max_prompt_tokens"], llm.config.max_model_len - 8),
        max_batch=batch_size,
    )

    rows = []
    for policy in policies:
        rows.append(
            _paper_policy_cell(
                llm,
                policy,
                prompts=prompts,
                token_ids=token_ids,
                oracle=oracle,
                capacity=capacity,
                batch_size=batch_size,
                output_tokens=output_tokens,
                warmup_requests=warmup_requests,
                cfg=cfg,
                errors=errors,
            )
        )
    return {"capacity": capacity, "rows": rows}


def _paper_policy_cell(
    llm,
    policy: str,
    *,
    prompts,
    token_ids,
    oracle,
    capacity,
    batch_size: int,
    output_tokens: int,
    warmup_requests: int,
    cfg,
    errors,
) -> dict:
    """在已建好的引擎上换一档策略，用离线批驱动重放同一份请求列表。

    换策略只需替换 ``free_block_ids``。**必须先 ``reset_prefix_cache`` 再换队列**——
    新队列在构造时按块的 ``hash`` 区分「纯空块」与「空闲缓存块」，上一档留下的 hash
    会让它把陈旧内容当成可复用的缓存块建进分区，等于给后一档白送一个热 cache。
    """
    import torch

    from myvllm import SamplingParams
    from myvllm.engine.prefix_cache import make_free_block_queue
    from tests.benchmarks.bench_prefix_cache import _PolicyDecisionProbe, hit_capture, prefill_accounting
    from tests.benchmarks.bench_serving import _ServingProbe
    from tests.benchmarks.steploop import percentile, run_offline_batches

    manager = llm.scheduler.block_manager
    manager.reset_prefix_cache()
    manager.free_block_ids = make_free_block_queue(policy, manager.blocks)

    base = {
        "policy": policy,
        "workload": cfg["workload"],
        "batch_size": batch_size,
        "output_tokens": output_tokens,
        "warmup_requests": warmup_requests,
        **cfg.get("request_list_fields", {}),
    }
    params = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=output_tokens) for _ in prompts
    ]
    probes: list = []
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _ServingProbe(llm) as serving_probe, _PolicyDecisionProbe(llm, bool(cfg.get("probe_decisions"))) as dp:
            run = run_offline_batches(llm, prompts, params, batch_size=batch_size, probe_out=probes)
        torch.cuda.synchronize()
    except errors as e:
        return {
            **base,
            **capacity,
            "status": (
                f"run_failed:{e!r} (free_blocks={len(manager.free_block_ids)}, "
                f"used_blocks={len(manager.used_block_ids)})"
            )[:300],
        }

    hit_probe = probes[0]
    records = run.request_records()
    # records 与 prompts 同序（离线批按提交顺序累积），可按下标对齐 oracle
    actual = [hit_probe.hits.get(r["seq_id"], 0) for r in records]
    capture = hit_capture(actual, oracle)

    counted = records[warmup_requests:]
    ttfts = [r["ttft_s"] for r in counted if isinstance(r.get("ttft_s"), (int, float))]
    cell = {
        **base,
        **capacity,
        **serving_probe.to_json(),
        **capture,
        **prefill_accounting(
            total_prompt_tokens=int(capacity["total_prompt_tokens"]),
            measured_prefill_tokens=run.prefill_tokens,
            prefix_hit_tokens=int(capture["prefix_hit_tokens"]),
            oracle_reuse_tokens=int(capture["oracle_reuse_tokens"]),
            num_requests=len(records),
        ),
        "status": "ok",
        "wall_s": run.wall_s,
        "num_steps": run.num_steps,
        "measured_decode_tokens": run.decode_tokens,
        "max_step_s": run.max_step_s,
        # 论文的主延迟量是请求级 TTFT 的**均值**，p50/p95 只作补充（§11.5）
        "mean_ttft_s": run.mean_ttft_s(skip_requests=warmup_requests),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "num_counted_requests": len(counted),
        "policy_stats": manager.free_block_ids.stats(),
        "policy_decision_p50_us": percentile(dp.samples_us, 50),
        "policy_decision_p99_us": percentile(dp.samples_us, 99),
        "num_policy_decisions": len(dp.samples_us),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "request_records": records,
    }
    return cell


# --- 父进程驱动 ----------------------------------------------------------------


def run_paper_group(
    request_list,
    *,
    model_path: str,
    quantization: str | None = "compressed-tensors",
    kvcache_dtype: str = "int8",
    policies: "Sequence[str]" = PAPER_POLICIES,
    batch_size: int = 1,
    output_tokens: int = 1,
    warmup_requests: int = 0,
    engine_kwargs: "dict[str, Any] | None" = None,
    probe_decisions: bool = False,
    workdir: str | None = None,
) -> dict:
    """在子进程里跑一套 workload 的全部策略，返回 ``{"capacity": ..., "rows": [...]}``。

    默认值就是 §11.5 的本机契约：Qwen3-4B compressed-tensors W8A8 + INT8 KV、
    batch=1、每请求输出 1 token。缩减规模由调用方在构造 ``request_list`` 时决定，
    并已记在 ``PaperRequestList.scaled_from`` 里。

    Args:
        request_list: ``paper_workloads.PaperRequestList``。
        model_path: 模型 / 产物目录。
        quantization: 传给 ``LLM`` 的量化路径标识；原精度模型传 None。
        kvcache_dtype: KV 精度轴，与量化正交。
        policies: 轮转的策略档。默认三档同组，保证不等容量成为不可能。
        batch_size / output_tokens: 论文主实验是 1 / 1，改动会失去可比性。
        warmup_requests: 按**请求下标**裁掉的 warmup 段；这些请求照常执行并写 cache。
        engine_kwargs: 透传给 ``LLM`` 的引擎参数。
        probe_decisions: 是否采集策略决策耗时（开销必须共同施于三档）。
        workdir: 子进程工作目录；默认用临时目录。

    Raises:
        ValueError: ``warmup_requests`` 吃掉了全部请求。
    """
    import tempfile

    from tests.benchmarks.paper_workloads import warmup_split
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    warmup_split(len(request_list.prompts), warmup_requests)  # 只为校验，值不用

    config = {
        "policies": list(policies),
        "workload": request_list.workload,
        "prompts": list(request_list.prompts),
        "batch_size": batch_size,
        "output_tokens": output_tokens,
        "warmup_requests": warmup_requests,
        "probe_decisions": probe_decisions,
        "engine_kwargs": dict(engine_kwargs or {}),
        "request_list_fields": request_list.manifest_fields(),
    }
    request = WorkerRequest(
        operation="paper_cell_group",
        model_path=str(model_path),
        quantization=quantization,
        config=config,
        kvcache_dtype=kvcache_dtype,
    )
    if workdir:
        return run_worker(request, workdir)
    with tempfile.TemporaryDirectory() as tmp:
        return run_worker(request, tmp)
