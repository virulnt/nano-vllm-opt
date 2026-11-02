"""Isolated engine replays and main-model weight measurements on RTX 5090."""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from benchmark.protocol import fingerprint_dataset, write_result_document

RECIPE = json.loads(Path(__file__).with_name('qwen35-9b.json').read_bytes())
COUNTERS = ('preemptions', 'swap_preemptions', 'swap_overflow_recompute', 'repeat_preemptions',
            'recomputed_prefill_tokens', 'swap_out_bytes', 'swap_in_bytes')


@dataclass
class Request:
    arrival: float
    prompt: list[int]
    length: int


def replay(engine, plan, params, timeout, *, clock=time.perf_counter, sleep=time.sleep):
    """A speculative step delivers its entire burst at one timestamp, not interpolated token times."""
    rows, active = [], {}
    start = clock()
    while len(rows) < len(plan) or active:
        elapsed = clock() - start
        if elapsed > timeout:
            raise TimeoutError(f'replay exceeded {timeout}s; {len(active)} requests in flight')
        while len(rows) < len(plan) and plan[len(rows)].arrival <= elapsed:
            req = plan[len(rows)]
            engine.add_request(req.prompt, params(req.length))
            seq = engine.scheduler.waiting[-1]
            row = {'request_id': len(rows), 'planned_arrival_s': req.arrival, 'completed_at_s': None,
                       'num_output_tokens': 0, 'token_delivery_offsets_s': [], 'delivery_chunk_sizes': []}
            rows.append(row)
            active[seq.seq_id] = (seq, row, req.length)
        if not active:
            sleep(max(0, plan[len(rows)].arrival - (clock() - start)))
            continue
        outputs, _, _ = engine.step()
        now = clock() - start
        for sid, tokens, finish in outputs:
            seq, row, expected = active[sid]
            if tokens:
                row['token_delivery_offsets_s'].append(now)
                row['delivery_chunk_sizes'].append(len(tokens))
                row['num_output_tokens'] += len(tokens)
            if finish is not None:
                if row['num_output_tokens'] != expected:
                    raise ValueError('request did not complete its frozen output length')
                row.update(completed_at_s=now, num_preemptions=seq.num_preemptions)
                del active[sid]
    return rows


def engine_for(model, settings):
    import torch

    from myvllm import LLM

    if '5090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('this recipe requires RTX 5090')
    model_cfg = json.loads((Path(model) / 'config.json').read_bytes())
    text_cfg = model_cfg.get('text_config', model_cfg)
    if (text_cfg['hidden_size'], text_cfg['num_hidden_layers']) != (4096, 32):
        raise ValueError('expected Qwen3.5-9B model geometry')
    engine = LLM(model, **settings)
    actual = {key: getattr(engine.config, key) for key in settings}
    for key in settings:
        if actual[key] != settings[key]:
            raise ValueError(f'{key}: requested {settings[key]!r}, actual {actual[key]!r}')
    return engine


def run(module, args, make_plan, summarize, compare):
    cfg = RECIPE[module]
    if args.arm is None:
        args.out.mkdir(parents=True, exist_ok=False)
        results = []
        for arm in cfg['arms']:
            subprocess.run([sys.executable, '-m', 'benchmark.' + module, *sys.argv[1:], '--arm', arm],
                           env={**os.environ, 'TORCH_COMPILE_DISABLE': '0'}, check=True)
            result = json.loads((args.out / (arm + '.json')).read_bytes())
            del result['records']  # Raw deliveries stay on disk, not resident during the next arm.
            results.append(result)
        if len({r['input_hash'] for r in results}) != 1:
            raise ValueError('different workloads across arms')
        print(json.dumps(compare(results), indent=2))
        return

    path = args.out / (args.arm + '.json')
    if path.exists() or path.with_suffix('.manifest.json').exists():
        raise FileExistsError(path)
    settings = RECIPE['engine'] | cfg['engine'] | cfg['arms'][args.arm] | {'mtp_model': str(args.mtp_model.resolve())}
    config = {'engine': settings, 'model': str(args.model.resolve()), 'arm': args.arm, 'seed': cfg['seed'], 'workload': cfg}
    digest = ''
    try:
        plan, warmup_len, temperature, timeout = make_plan(args, cfg)
        digest = fingerprint_dataset(vars(req) for req in plan)
        import torch

        from myvllm import SamplingParams

        engine = engine_for(config['model'], settings)
        def params(n):
            return SamplingParams(temperature=temperature, max_tokens=n, ignore_eos=True)

        engine.generate([[7] * warmup_len], [SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)], use_tqdm=False)
        for k in range(2, 17):
            engine.generate([[9, 9, 9, k] for _ in range(k)],
                            [SamplingParams(temperature=0, max_tokens=3, ignore_eos=True) for _ in range(k)], use_tqdm=False)
        torch.cuda.synchronize()
        engine.scheduler.block_manager.reset_prefix_cache()
        stats = engine.scheduler.stats
        before = {key: getattr(stats, key) for key in COUNTERS}
        rows = replay(engine, plan, params, timeout)
        counters = {'run_' + key: getattr(stats, key) - value for key, value in before.items()}
        result = dict(status='ok', arm=args.arm, input_hash=digest, records=rows,
                      kv_blocks=engine.config.num_kvcache_blocks, **summarize(rows, counters, cfg))
    except Exception as exc:
        write_result_document(path, {'status': 'error', 'error': repr(exc)}, config=config, dataset_fingerprint=digest)
        raise
    write_result_document(path, result, config=config, artifact_path=artifact(args.model),
                          dataset_fingerprint=digest, warmup=16, repeats=1)


def parser(module):
    p = argparse.ArgumentParser(description=module)
    for name in ('model', 'mtp-model', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--arm', choices=RECIPE[module]['arms'], help=argparse.SUPPRESS)
    return p


def artifact(model):
    # Upstream BF16 weights and some compressed-tensors exports have no project artifact manifest.
    return model if (model / 'artifact_manifest.json').is_file() else None


def capacity():
    p = argparse.ArgumentParser(description='Measure main model parameter bytes, excluding KV and draft state')
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--dtype', required=True, choices=('bf16', 'fp8'))
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix('.manifest.json').exists():
        raise FileExistsError(args.out)
    settings = {'kvcache_dtype': args.dtype, 'kvcache_block_size': 256 if args.dtype == 'bf16' else 16,
                    'enable_prefix_cache': False, 'enforce_eager': False, 'gpu_memory_utilization': 0.9,
                    'max_model_len': 32768, 'max_num_batched_tokens': 2048, 'max_num_seqs': 64,
                    'quantization': None if args.dtype == 'bf16' else 'w8a8_fp8'}
    if args.dtype == 'fp8':
        settings['w8a8_producer_fusion'] = False
    config = {'model': str(args.model.resolve()), 'engine': settings}
    try:
        engine = engine_for(config['model'], settings)
        size = sum(p.numel() * p.element_size() for p in engine.model_runner.model.parameters())
    except Exception as exc:
        write_result_document(args.out, {'status': 'error', 'error': repr(exc)}, config=config)
        raise
    write_result_document(args.out, {'weight_bytes': size, 'weight_gib': size / 2**30}, config=config,
                          artifact_path=artifact(args.model), repeats=1)
    print(f'{size / 2**30:.2f} GiB')


if __name__ == '__main__':
    capacity()
