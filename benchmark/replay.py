"""Isolated engine replays and main-model weight / KV capacity measurements on RTX 5090."""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

from benchmark.protocol import fingerprint_dataset, write_json_atomic, write_result_document

RECIPE = json.loads(Path(__file__).with_name('qwen35-9b.json').read_bytes())
COUNTERS = ('preemptions', 'swap_preemptions', 'swap_overflow_recompute', 'repeat_preemptions',
            'repeat_preemptions_no_progress', 'swap_release_waits', 'headroom_deferrals',
            'proactive_swap_preemptions', 'admissions_during_restore', 'swap_restore_reused_blocks', 'swap_restore_h2d_blocks',
            'swap_overflow_lease', 'swap_overflow_pages', 'swap_failures',
            'recomputed_prefill_tokens', 'swap_out_bytes', 'swap_in_bytes', 'scheduled_draft_tokens')


@dataclass
class Request:
    arrival: float
    prompt: list[int]
    length: int


def replay(engine, plan, params, timeout, *, clock=time.perf_counter, sleep=time.sleep,
           diagnostics=None, records=None, record_token_ids=False):
    """A speculative step delivers its entire burst at one timestamp, not interpolated token times."""
    # Caller owns partial records so a failed step/timeout cannot discard earlier deliveries.
    rows, active = records if records is not None else [], {}
    if diagnostics is None:
        diagnostics = {}
    diagnostics.update(run_prefill_tokens=0, run_empty_steps=0, run_empty_step_time_s=0.0,
                       run_batch_size_histogram={})
    start = clock()
    try:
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
            scheduled_before = engine.scheduler.stats.scheduled_sequences
            step_start = clock()
            outputs, prefill_tokens, _ = engine.step()
            now = clock() - start
            batch_size = engine.scheduler.stats.scheduled_sequences - scheduled_before
            histogram = diagnostics['run_batch_size_histogram']
            histogram[str(batch_size)] = histogram.get(str(batch_size), 0) + 1
            diagnostics['run_prefill_tokens'] += prefill_tokens
            if batch_size == 0:
                diagnostics['run_empty_steps'] += 1
                diagnostics['run_empty_step_time_s'] += now + start - step_start
            length_errors = []
            for sid, tokens, finish in outputs:
                seq, row, expected = active[sid]
                if tokens:
                    if not row['token_delivery_offsets_s']:
                        row['ttft_s'] = now - row['planned_arrival_s']
                    row['token_delivery_offsets_s'].append(now)
                    row['delivery_chunk_sizes'].append(len(tokens))
                    row['num_output_tokens'] += len(tokens)
                    if record_token_ids:
                        row.setdefault('output_token_ids', []).extend(tokens)
                if finish is not None:
                    if row['num_output_tokens'] != expected:
                        length_errors.append(row['request_id'])
                    row.update(completed_at_s=now, num_preemptions=seq.num_preemptions)
                    del active[sid]
            # A returned step has already delivered every row, even if validation or its deadline failed.
            if length_errors:
                raise ValueError(f'requests {length_errors} did not complete their frozen output length')
            if now > timeout:
                raise TimeoutError(f'replay exceeded {timeout}s; {len(active)} requests in flight')
    finally:
        for seq, row, _ in active.values():
            row['num_preemptions'] = seq.num_preemptions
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


def resolved_engine_config(config):
    """Snapshot Config inputs after preflight/allocation, including JSON-safe HF geometry."""
    resolved = {field.name: getattr(config, field.name) for field in fields(config)
                if field.init and field.name != 'hf_config'}
    resolved['hf_config'] = (json.loads(config.hf_config.to_json_string(use_diff=False))
                             if config.hf_config is not None else None)
    return resolved


def replay_counters(stats, before, indexes, prefix_before, diagnostics):
    counters = {'run_' + key: getattr(stats, key) - value for key, value in before.items()}
    counters.update(diagnostics)
    counters.update({'run_' + name + '_' + key: getattr(indexes[name].stats, key) - value
                     for name, snapshot in prefix_before.items() for key, value in snapshot.items()})
    return counters


def arm_settings(module, arm, mtp_model):
    cfg = RECIPE[module]
    return RECIPE['engine'] | cfg['engine'] | cfg['arms'][arm] | {'mtp_model': str(mtp_model.resolve())}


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
        comparison = compare(results)
        write_json_atomic(args.out / 'comparison.json', comparison)
        print(json.dumps(comparison, indent=2))
        return

    path = args.out / (args.arm + '.json')
    if path.exists() or path.with_suffix('.manifest.json').exists():
        raise FileExistsError(path)
    settings = arm_settings(module, args.arm, args.mtp_model)
    config = {'engine_requested': settings, 'engine': None, 'model': str(args.model.resolve()),
              'arm': args.arm, 'seed': cfg['seed'], 'workload': cfg}
    digest = ''
    engine, before = None, None
    plan, rows, diagnostics = [], [], {}
    indexes, prefix_before = {}, {}
    stage = 'plan'
    try:
        plan, warmup_len, temperature, timeout = make_plan(args, cfg)
        digest = fingerprint_dataset(vars(req) for req in plan)
        config['sampling'] = {'temperature': temperature, 'presence_penalty': 0, 'ignore_eos': True}
        if settings.get('speculative_method') == 'mtp' and temperature != 0:
            raise ValueError('MTP replay requires temperature=0 before loading the engine')
        import torch

        from myvllm import SamplingParams

        stage = 'engine'
        engine = engine_for(config['model'], settings)
        config['engine'] = resolved_engine_config(engine.config)
        def params(n):
            return SamplingParams(temperature=temperature, max_tokens=n, ignore_eos=True)

        stage = 'warmup'
        engine.generate([[7] * warmup_len], [SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)], use_tqdm=False)
        for k in range(2, 17):
            engine.generate([[9, 9, 9, k] for _ in range(k)],
                            [SamplingParams(temperature=0, max_tokens=3, ignore_eos=True) for _ in range(k)], use_tqdm=False)
        warmup_batches = 16
        if module == 'preemption':
            # 三个输出 token 无法覆盖 k=4 的满宽验证。按实际到达批次预热，
            # 避免首次调用耗时改变后续请求到达时的 KV 压力。
            for size in (cfg['per_group'], engine.config.max_num_seqs):
                batch = plan[:size]
                started = time.perf_counter()
                engine.generate([r.prompt for r in batch], [params(min(64, r.length)) for r in batch], use_tqdm=False)
                torch.cuda.synchronize()
                print(f"Preemption warmup B={len(batch)}: {time.perf_counter() - started:.3f} s", flush=True)
                warmup_batches += 1
        torch.cuda.synchronize()
        engine.scheduler.block_manager.reset_prefix_cache()
        stats = engine.scheduler.stats
        before = {key: getattr(stats, key) for key in COUNTERS}
        if module == 'preemption':
            before['swap_decode_page_waits'] = stats.swap_decode_page_waits
        indexes = {'gdn_gpu': engine.scheduler.hybrid_state_index,
                   'gdn_host': engine.scheduler.hybrid_host_index}
        prefix_before = {name: vars(index.stats).copy() for name, index in indexes.items() if index is not None}
        stage = 'replay'
        replay(engine, plan, params, timeout, diagnostics=diagnostics, records=rows)
        counters = replay_counters(stats, before, indexes, prefix_before, diagnostics)
        stage = 'summary'
        result = dict(status='ok', arm=args.arm, input_hash=digest, records=rows,
                      kv_blocks=engine.config.num_kvcache_blocks, **summarize(rows, counters, cfg))
    except Exception as exc:
        counters = (replay_counters(engine.scheduler.stats, before, indexes, prefix_before, diagnostics)
                    if before is not None else {})
        result = {'status': 'error', 'error': repr(exc), 'stage': stage, 'arm': args.arm, 'input_hash': digest,
                  'planned_requests': len(plan), 'records': rows, 'observation': counters,
                  'kv_blocks': engine.config.num_kvcache_blocks if engine is not None else None}
        write_result_document(path, result, config=config, dataset_fingerprint=digest)
        raise
    write_result_document(path, result, config=config, artifact_path=artifact(args.model),
                          dataset_fingerprint=digest, warmup=warmup_batches, repeats=1)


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
    p = argparse.ArgumentParser(description='Measure main model parameters and allocated KV capacity with MTP')
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--mtp-model', required=True, type=Path)
    p.add_argument('--dtype', required=True, choices=('bf16', 'fp8'), help='main model weight format')
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix('.manifest.json').exists():
        raise FileExistsError(args.out)
    settings = arm_settings('prefix_cache', 'no_cache', args.mtp_model)
    if args.dtype == 'bf16':
        settings['quantization'] = None
    config = {'model': str(args.model.resolve()), 'engine_requested': settings, 'engine': None}
    try:
        engine = engine_for(config['model'], settings)
        config['engine'] = resolved_engine_config(engine.config)
        size = sum(p.numel() * p.element_size() for p in engine.model_runner.model.parameters())
        blocks = engine.config.num_kvcache_blocks
        result = {'weight_bytes': size, 'weight_gib': size / 2**30, 'kv_blocks': blocks,
                  'kv_tokens_capacity': blocks * engine.config.kvcache_block_size}
    except Exception as exc:
        write_result_document(args.out, {'status': 'error', 'error': repr(exc)}, config=config)
        raise
    write_result_document(args.out, result, config=config, artifact_path=artifact(args.model), repeats=1)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    capacity()
