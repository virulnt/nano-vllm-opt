"""BF16 GDN verify：比较 FlashInfer、CUDA gated 与 CuTe SIMT。"""

import argparse
import math
import random
import statistics
from importlib.metadata import version
from pathlib import Path

import torch

from benchmark.mtp_gemm_sm89_bench import capture, timings
from benchmark.protocol import write_result_document
from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_multi_packed
from operators.recurrent.gdn.cute import gdn_decode_core_packed, gdn_decode_core_simt_multi_packed
from operators.recurrent.gdn.cute.gated_norm import gated_norm

_SLOT_GROUPS = 4
_FLASHINFER_RELATIVE_L2_LIMIT = 0.02


def _flashinfer_bf16_paths(qkv, ba, z, a_log, bias, norm, pool, slots, steps):
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

    groups, batch = slots.shape
    q, k, v = (x.reshape(batch, steps, heads, 128).contiguous()
               for x, heads in zip(qkv.split((2048, 2048, 4096), dim=-1), (16, 16, 32)))
    b, a = (x.reshape(batch, steps, 32).contiguous() for x in ba.split(32, dim=-1))
    # 本仓库状态为 K×V，FlashInfer 为 V×K；使用相同的逻辑初态，转换不计入 core。
    state = pool[-groups * batch:].transpose(-1, -2).contiguous()
    # FlashInfer SM120 要求每次传入的 int32 索引首地址按 32 字节对齐。
    index_stride = ((batch + 7) // 8) * 8
    indices = torch.empty((groups, index_stride), device=pool.device, dtype=torch.int32)[:, :batch]
    indices.copy_(torch.arange(groups * batch, device=pool.device, dtype=torch.int32).view(groups, batch))
    checkpoints = torch.empty((groups, batch, steps, 32, 128, 128), device=pool.device, dtype=pool.dtype)
    out = torch.empty((batch, steps, 32, 128), device=pool.device, dtype=qkv.dtype)
    raw = out.view_as(z)

    def core(i):
        gated_delta_rule_decode_pretranspose(
            q, k, v, None, a_log, a, bias, b, output=out,
            initial_state=state, initial_state_indices=indices[i],
            intermediate_states_buffer=checkpoints[i], disable_state_update=True, backend="flashinfer",
        )
        return raw

    def core_gated(i):
        return gated_norm(core(i), z, norm, out=raw)

    return core, core_gated, state, checkpoints


def _relative_l2(actual, reference):
    actual, reference = actual.float(), reference.float()
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()


def run_case(lengths, rand, graph_steps, rounds, rng):
    batch, rows, steps = len(lengths), sum(lengths), max(lengths)
    qkv, ba, z = rand(rows, 8192), rand(rows, 64), rand(rows, 32, 128)
    a_log, bias, norm = rand(32, dtype=torch.float32), rand(32), rand(128)
    # T=1 的原地路径在单次 replay 内也不能重复读已经更新的槽。
    groups = graph_steps if steps == 1 else _SLOT_GROUPS
    start = batch * steps * groups
    pool = rand(start + groups * batch, 32, 128, 128) * 0.1
    writes = torch.arange(start, device="cuda").view(groups, batch, steps)
    slots = torch.arange(start, start + groups * batch, device="cuda").view(groups, batch)
    initial = pool[start:].clone() if steps == 1 else None
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    raw = torch.empty_like(z)

    def reset_initial():
        if initial is not None:
            pool[start:].copy_(initial)

    def cuda_gated(i):
        return gdn_decode_core_gated_norm_multi_packed(
            qkv, ba, z, a_log, bias, pool, slots[i], writes[i], cu, norm, num_key_heads=16,
        )

    def simt_raw_inplace(i):
        return gdn_decode_core_packed(qkv, ba, a_log, bias, pool, slots[i], out=raw)

    def simt_raw(i):
        return gdn_decode_core_simt_multi_packed(qkv, ba, a_log, bias, pool, slots[i], writes[i], cu, out=raw)

    def simt_gated(i):
        return gated_norm(simt_raw(i), z, norm, out=raw)

    paths = {"cuda_gated": cuda_gated}
    checks = {}
    failures = {}
    if steps == 1:
        # SIMT raw 原地写回；cuda_gated 仍写入独立槽，两者不是相同的算子契约。
        paths["simt_raw_inplace"] = simt_raw_inplace
    else:
        # 同一状态池的输出槽会被下一条路径覆盖，先保存 CUDA 参照。
        ref = cuda_gated(0)
        checkpoint_slots = writes[0][torch.arange(steps, device=pool.device) < cu.diff()[:, None]]
        expected = pool.index_select(0, checkpoint_slots)
        try:
            actual = simt_gated(0)
            checks.update(
                simt_gated_relative_l2=_relative_l2(actual, ref),
                simt_checkpoint_relative_l2=_relative_l2(pool.index_select(0, checkpoint_slots), expected),
            )
            if all(err < _FLASHINFER_RELATIVE_L2_LIMIT for err in checks.values()):
                paths.update(cute_simt_raw=simt_raw, cute_simt_gated=simt_gated)
            else:
                failures["cute_simt"] = f"BF16 verify 校验未通过：{checks}"
        except (RuntimeError, ValueError) as exc:
            failures["cute_simt"] = str(exc)

        # FlashInfer 的多 token 入口是规则 [B,T] 布局；不给 ragged 形状补 pad 后冒充同工作量。
        if all(length == steps for length in lengths):
            try:
                fi_raw, fi_gated, fi_state, fi_checkpoints = _flashinfer_bf16_paths(
                    qkv, ba, z, a_log, bias, norm, pool, slots, steps,
                )
                fi_checkpoints[0].fill_(float("nan"))
                actual = fi_gated(0)
                expected_checkpoints = expected.view(batch, steps, 32, 128, 128)
                checks.update(
                    flashinfer_gated_relative_l2=_relative_l2(actual, ref),
                    flashinfer_checkpoint_relative_l2=_relative_l2(
                        fi_checkpoints[0].transpose(-1, -2), expected_checkpoints,
                    ),
                    flashinfer_initial_state_unchanged=torch.equal(
                        fi_state, pool[-groups * batch:].transpose(-1, -2),
                    ),
                )
                if (checks["flashinfer_initial_state_unchanged"]
                        and checks["flashinfer_gated_relative_l2"] < _FLASHINFER_RELATIVE_L2_LIMIT
                        and checks["flashinfer_checkpoint_relative_l2"] < _FLASHINFER_RELATIVE_L2_LIMIT):
                    paths.update(flashinfer_bf16_raw=fi_raw, flashinfer_bf16_gated=fi_gated)
                else:
                    failures["flashinfer_bf16"] = f"BF16 verify 校验未通过：{checks}"
            except (AssertionError, ImportError, RuntimeError, ValueError) as exc:
                failures["flashinfer_bf16"] = str(exc)

    graphs = {}
    for name, fn in paths.items():
        try:
            reset_initial()
            fn(0)
            reset_initial()
            graphs[name] = capture(fn, (i % groups for i in range(graph_steps)))
        except (RuntimeError, ValueError) as exc:
            failures[name] = str(exc)
    samples = timings(graphs, graph_steps, rounds, rng, prepare_replay=reset_initial if steps == 1 else None)
    med = {name: round(statistics.median(vals), 2) for name, vals in samples.items()}
    print(lengths, med, flush=True)
    return {"lengths": lengths, "status": "error" if failures else "ok", "failures": failures,
            "checks": {k: v if math.isfinite(v) else None for k, v in checks.items()},
            "samples_us": samples, "median_us": med}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.steps < 1 or args.rounds < 1:
        p.error("steps 和 rounds 必须为正")
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        p.error("结果或 manifest 已存在")
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    results = []
    config = vars(args) | {"out": str(args.out), "slot_groups_t1": args.steps, "slot_groups_verify": _SLOT_GROUPS,
                           "flashinfer_version": version("flashinfer-python"),
                           "flashinfer_bf16_relative_l2_limit": _FLASHINFER_RELATIVE_L2_LIMIT}
    for lengths in ((1,), (5,), (5, 5, 5, 5), (5, 1, 3, 2), (5,) * 16):
        results.append(run_case(lengths, rand, args.steps, args.rounds, rng))
        write_result_document(args.out, results, config=config, warmup=1, repeats=args.rounds)
    if any(row["status"] != "ok" for row in results):
        raise SystemExit(f"存在失败格，详见 {args.out}")


if __name__ == "__main__":
    main()
