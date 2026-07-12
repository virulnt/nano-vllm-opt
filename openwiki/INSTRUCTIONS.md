# Documentation Goals

This repository is an AI inference runtime optimization project derived from nano-vLLM.

The wiki should explain the system from an AI infrastructure and systems perspective.

Do NOT organize the wiki primarily as file-by-file or class-by-class documentation.

Organize documentation around execution paths, state ownership, memory management, scheduling decisions, CPU/GPU data movement, and performance-critical mechanisms.

## Primary Architecture Topics

Prioritize the following topics:

1. System overview and differences from the upstream nano-vLLM baseline.
2. End-to-end request lifecycle:
   request arrival → admission → prefill → decode → completion.
3. Scheduler and memory management:
   admission control, block allocation, memory pressure, preemption, and scheduling state.
4. Prefix cache:
   block hashing, refcount lifecycle, reuse, ARC policy, and eviction behavior.
5. Hybrid model state:
   Attention KV cache together with GDN recurrent / convolution state.
6. Hybrid-state checkpoint, preemption, swap, and restore.
7. CPU/GPU memory ownership:
   GPU buffers, pinned host memory, asynchronous D2H/H2D transfers, CUDA streams, and CUDA events.
8. Quantization:
   weight quantization, activation quantization, KV-cache quantization, scale granularity, and runtime data flow.
9. CUDA kernels:
   fused RMSNorm / activation quantization, SiLU-related fusion, attention kernels, and other performance-critical kernels.
10. Benchmark methodology:
    TTFT, ITL/TPOT, E2E latency, throughput, goodput, KV-cache utilization, preemptions, swap metrics, and SLO methodology.

## Documentation Rules

Important architectural claims must be grounded in actual source code or tests.

Do not infer behavior only from:
- filenames,
- class names,
- function names,
- comments,
- README descriptions.

When possible, trace the real call path and reference concrete source files, classes, and functions.

Clearly distinguish:

- current implementation,
- intended design,
- experimental feature,
- benchmark result,
- future work.

Do not present planned or experimental behavior as implemented behavior.

## Execution and State Modeling

For important execution paths, document:

- caller and callee,
- state transition,
- object or subsystem that owns the state,
- allocation and deallocation points,
- CPU/GPU location,
- synchronous versus asynchronous execution,
- synchronization mechanism,
- failure or fallback behavior.

Pay particular attention to:

- request state,
- KV block ownership,
- prefix-cache block lifecycle,
- GDN state ownership,
- checkpoint lifetime,
- host swap slot lifetime,
- CUDA stream/event dependencies.

## Hybrid-State Requirements

The wiki should explicitly explain why restoring Attention KV alone is insufficient for hybrid Attention + GDN models.

Document how a valid reusable token boundary is determined from:

- available KV prefix,
- GPU GDN checkpoints,
- host GDN checkpoints.

Explain checkpoint consistency and how KV and recurrent state correspond to the same token boundary.

## Performance Documentation

Do not describe something as an optimization without explaining the mechanism.

For each important optimization, document:

1. original bottleneck,
2. baseline execution/data movement,
3. modified execution/data movement,
4. expected performance mechanism,
5. possible trade-offs,
6. available benchmark evidence.

For CUDA kernels, discuss where applicable:

- global-memory traffic,
- intermediate reads/writes,
- kernel-launch overhead,
- reductions,
- synchronization,
- register/shared-memory usage,
- occupancy,
- arithmetic intensity.

## Benchmark Documentation

Benchmark pages must keep workload configuration next to reported results.

Important configuration includes:

- model,
- precision / quantization mode,
- input length,
- output length,
- arrival model,
- request rate or concurrency,
- KV cache configuration,
- block size,
- GPU memory utilization,
- eager / CUDA graph mode when relevant.

Do not compare benchmark numbers produced under materially different configurations without explicitly identifying the difference.

## Diagrams

Prefer diagrams that expose real engineering relationships.

Useful diagrams include:

- subsystem architecture,
- request lifecycle,
- state ownership,
- KV/GDN memory hierarchy,
- preemption / swap state machine,
- CPU ↔ GPU data movement,
- CUDA critical paths.

Avoid decorative architecture diagrams that do not correspond to verified implementation behavior.

## Source Priority

When determining behavior, use evidence in this order:

1. current implementation,
2. tests,
3. benchmark code and configuration,
4. comments and docstrings,
5. README and design documents.

If sources disagree, describe the discrepancy rather than silently choosing one.

## Scope

Focus documentation on mechanisms that help an engineer understand, debug, optimize, or explain the inference runtime.

Avoid spending substantial documentation space on:

- trivial utility functions,
- generated files,
- formatting helpers,
- boilerplate configuration,
- vendored dependencies,
- ordinary wrappers with no architectural significance.