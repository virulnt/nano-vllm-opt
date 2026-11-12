"""CUDA Graph 交错计时。"""

import torch


def capture(fn, inputs):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for value in inputs:
            fn(value)
    return graph


def timings(graphs, steps, rounds, rng, *, prepare_replay=None):
    samples = {name: [] for name in graphs}
    for graph in graphs.values():
        if prepare_replay is not None:
            prepare_replay()
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    names = list(graphs)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            if prepare_replay is not None:
                prepare_replay()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / steps)
    return samples
