"""RTX 5090 B1T5: projected QKV through gated output (including both checkpoint pools)."""
import argparse
import random
from statistics import median

import torch

from benchmark.protocol import fingerprint_dataset, write_result_document
from operators.gdn.cuda import causal_conv_update_packed_multi
from operators.gdn.cute import gdn_decode_core_simt_multi_packed, verify5_conv_gated
from operators.gdn.cute.decode import gated_norm


def run(args):
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This verify benchmark requires an SM120 GPU")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rand = lambda *shape: torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    # The separated conv overwrites its input. Each graph node gets a fresh row stack;
    # restore all inputs before (not during) every timed replay.
    source = rand(args.steps, 5, 12288)
    inputs = source.clone()
    ba, log, bias, norm = rand(5, 64), rand(32).float(), rand(32), rand(128)
    w, hist, pool = rand(8192, 4), rand(24, 8192, 4), rand(24, 32, 128, 128)
    writes = torch.arange(20, device='cuda').view(4, 1, 5)
    slots = writes[:, 0, :1]
    cu = torch.tensor([0, 5], device='cuda')
    out = rand(5, 32, 128)
    initial = hist.clone(), pool.clone()
    fi_initial = pool.transpose(-1, -2).contiguous()
    fi_state = fi_initial.clone()
    fi_ckpt = fi_state[:20].view(4, 1, 5, 32, 128, 128)
    fi_idx = torch.zeros(4, 8, device='cuda', dtype=torch.int32)
    fi_idx[:, 0] = slots[:, 0]
    def step(name, i):
        g = i % 4
        x, z = inputs[i, :, :8192], inputs[i, :, 8192:].view(5, 32, 128)
        src, dst = slots[g], writes[g]
        if name == 'fused':
            return verify5_conv_gated(x, ba, z, log, bias, pool, src, dst, cu, hist, w, norm, out=out)
        if name in ('separate', 'flashinfer'):
            causal_conv_update_packed_multi(x, hist, w, src, dst, cu, programmatic=True)
        if name == 'flashinfer':
            # Preserve projected row strides: do not charge FI for an unnecessary repack.
            q, k, v = [t.view(1, 5, -1, 128) for t in x.split([2048, 2048, 4096], -1)]
            b, a = [t.view(1, 5, 32) for t in ba.chunk(2, -1)]
            gated_delta_rule_decode_pretranspose(q, k, v, None, log, a, bias, b, output=out.unsqueeze(0),
                initial_state=fi_state, initial_state_indices=fi_idx[g, :1], intermediate_states_buffer=fi_ckpt[g],
                disable_state_update=True, backend='flashinfer')
        else:
            gdn_decode_core_simt_multi_packed(x, ba, log, bias, pool, src, dst, cu, out=out)
        return gated_norm(out, z, norm, out=out)

    graphs, checks = {}, {}
    for name in ('separate', 'fused', 'flashinfer'):
        hist.copy_(initial[0]); pool.copy_(initial[1]); inputs.copy_(source)
        actual = step(name, 0).clone()
        if name == 'separate':
            ref = actual, hist.clone(), pool.clone()
        torch.testing.assert_close(hist, ref[1], rtol=0, atol=0)
        state = fi_ckpt[0, 0].transpose(-1, -2) if name == 'flashinfer' else pool[:5]
        errors = [(v.float() - r.float()).norm().item() / r.float().norm().item()
                  for v, r in [(actual, ref[0]), (state, ref[2][:5])]]
        if not max(errors) <= (0.02 if name == 'flashinfer' else 0.001):
            raise RuntimeError((name, errors))
        torch.testing.assert_close(pool[5:], initial[1][5:], rtol=0, atol=0)
        checks[name] = errors
        inputs.copy_(source)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(args.steps):
                step(name, i)
        graphs[name] = graph
        hist.copy_(initial[0])
        (fi_state if name == 'flashinfer' else pool).copy_(fi_initial if name == 'flashinfer' else initial[1])
        inputs.copy_(source)
        graph.replay()
        replay_pool = fi_state.transpose(-1, -2) if name == 'flashinfer' else pool
        if name == 'separate':
            replay_ref = out.clone(), hist.clone(), pool.clone()
        torch.testing.assert_close(hist, replay_ref[1], rtol=0, atol=0)
        for val, expected in [(out, replay_ref[0]), (replay_pool, replay_ref[2])]:
            err = (val.float() - expected.float()).norm() / expected.float().norm()
            if not err < (0.02 if name == 'flashinfer' else 0.001):
                raise RuntimeError((name, 'graph replay', float(err)))
    samples = {name: [] for name in graphs}
    for _ in range(args.rounds):
        order = list(graphs); rng.shuffle(order)
        for name in order:
            inputs.copy_(source)
            hist.copy_(initial[0])
            (fi_state if name == 'flashinfer' else pool).copy_(fi_initial if name == 'flashinfer' else initial[1])
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[name].replay(); b.record(); b.synchronize()
            samples[name].append(a.elapsed_time(b) * 1000 / args.steps)
    medians = {k: median(v) for k, v in samples.items()}
    print(medians, flush=True)
    write_result_document(args.out, {'samples_us': samples, 'median_us': medians, 'relative_l2': checks},
                          config=vars(args), dataset_fingerprint=fingerprint_dataset([{
                              'seed': args.seed, 'dtype': 'bf16', 'batch': 1, 'positions': 5,
                              'projected_shape': list(source.shape), 'state_shape': list(pool.shape),
                          }]), warmup=1, repeats=args.rounds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--rounds', type=int, default=21)
    args = parser.parse_args()
    if args.steps <= 0 or args.rounds <= 0:
        parser.error("steps and rounds must be positive")
    from pathlib import Path

    from benchmark.protocol import manifest_path_for
    if Path(args.out).exists() or manifest_path_for(args.out).exists():
        parser.error("result or manifest already exists")
    run(args)
