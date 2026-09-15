"""ServeGen 推理负载（deepseek-r1）的单卡回放适配。

ServeGen（NSDI'26，https://github.com/alibaba/ServeGen）公开的是百炼生产数据处理后的
**client × 时段参数**，不是逐请求记录：每个 client 一对文件，`chunk-<id>-trace.csv` 按
600 s 窗口给出到达率、CV 与 Gamma/Weibull 参数，`chunk-<id>-dataset.json` 按 6 h 时段给出
输入/输出长度与思考占比的离散分布。因此这里生成的是「生产数据驱动的合成推理负载」，
不能称为某个模型的真实业务流量。

生成规则沿用上游 `servegen/construct.py` 与 `clientpool.py`（commit 见 `SERVEGEN_COMMIT`）
的数据语义：

- 每个 client 的每个 600 s 到达窗口独立采样，窗口速率 = 原始速率 × `rate_scale`，
  即保留时段内各 client 的相对流量；
- 数据窗口取不晚于到达窗口起点的最近一个非空时段；
- 同一请求的各长度字段共用**同一个**均匀随机数取分位数。这是上游的建模假设，
  不恢复原始逐请求的输入/输出联合分布，结果须随报告说明。

与上游的差异（都进 `GEN_ALGORITHM`，改动即视为另一份负载）：

- **到达采样**：上游抽 ceil(λT) 个间隔后整体缩放到铺满窗口，最后一个到达必然落在窗口
  终点被滤掉，每个窗口系统性少 1 个请求，λT<1 的低流量 client 永远生成 0 个。缩到单卡
  流量时大量 client 落进这一区间，相对流量会被扭曲。这里改为平稳更新过程：间隔按原分布
  抽样后把均值缩放到 1/λ（形状与 CV 不变），从窗口起点前若干个间隔开始预热，只保留落在
  窗口内的到达，于是期望请求数为 λT，低流量 client 按概率出现；
- 上游用 scipy 抽样，这里用 numpy `RandomState` 的同名分布，分布相同但不逐位一致；
- client 按 id 升序遍历（上游依赖 `os.listdir` 顺序，跨文件系统不确定）。

负载强度只有一个旋钮 `rate_scale`：各窗口目标速率 = 原始总速率 × `rate_scale`，保留时段内
各 client 的相对流量与起伏。截断只在显式给出上限时发生，截断请求数与 token 数随结果报告。
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SERVEGEN_COMMIT = "d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b"
GEN_ALGORITHM = "servegen-renewal-numpy-v2"
# 预热间隔数：更新过程从窗口起点前这么多个间隔开始，使窗口内的到达近似平稳。
_BURN_IN_GAPS = 32


@dataclass(frozen=True, slots=True)
class Client:
    client_id: int
    # 到达窗口起点(s) → (速率 req/s, CV, 模式名, 形状, 尺度)；空窗口为 None。
    trace: dict[int, tuple[float, float, str, float, float] | None]
    # 数据时段起点(s) → 字段名 → 在 [0, max_bin] 上的概率质量（已归一化）。
    dataset: dict[int, dict[str, np.ndarray]]


@dataclass(frozen=True, slots=True)
class Window:
    client_id: int
    start_s: float
    size_s: float
    rate: float
    arrival: tuple[str, float, float]
    dataset: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class Request:
    arrival_s: float
    client_id: int
    input_tokens: int
    output_tokens: int
    raw_input_tokens: int
    raw_output_tokens: int


def directory_sha256(directory: Path | str) -> str:
    """按文件名排序的 (文件名, 内容 sha256) 清单指纹；任一文件内容或集合变化都会改变它。"""
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("chunk-*")):
        digest.update(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n".encode())
    return digest.hexdigest()


def _pmf(text: str) -> np.ndarray | None:
    table = ast.literal_eval(text)
    if not table:
        return None
    first = next(iter(table))
    if isinstance(first, int):
        dense = np.zeros(max(table) + 1)
        for bin_index, weight in table.items():
            dense[bin_index] = weight
    else:
        dense = np.asarray(list(table.values()), dtype=float)
    total = dense.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"长度分布概率和为 {total}，不是 1")
    return dense


def load_clients(directory: Path | str) -> dict[int, Client]:
    """读取 ServeGen 数据目录；任一字段为空的数据时段整段跳过（与上游一致）。

    Raises:
        ValueError: 缺少配对的 trace 文件，或分布不合法。
    """
    directory = Path(directory)
    clients: dict[int, Client] = {}
    for dataset_path in sorted(directory.glob("chunk-*-dataset.json"),
                               key=lambda p: int(p.name.split("-")[1])):
        client_id = int(dataset_path.name.split("-")[1])
        dataset: dict[int, dict[str, np.ndarray]] = {}
        for start, fields in json.loads(dataset_path.read_text()).items():
            parsed = {name: _pmf(text) for name, text in fields.items()}
            if all(pmf is not None for pmf in parsed.values()):
                dataset[int(start)] = parsed
        trace_path = directory / f"chunk-{client_id}-trace.csv"
        if not trace_path.is_file():
            raise ValueError(f"client {client_id} 缺少 {trace_path.name}")
        trace = {}
        with open(trace_path) as fh:
            for row in csv.reader(fh):
                start, rate, cv, pattern, shape, scale = row
                trace[int(start)] = None if pattern == "" else (
                    float(rate), float(cv), pattern, float(shape), float(scale))
        clients[client_id] = Client(client_id, dict(sorted(trace.items())), dict(sorted(dataset.items())))
    if not clients:
        raise ValueError(f"{directory} 下没有 ServeGen 数据")
    return clients


def windows(clients: dict[int, Client], start_s: float, end_s: float) -> list[Window]:
    """取与 [start_s, end_s) 相交的非空到达窗口，时间平移到以 start_s 为 0。

    Raises:
        ValueError: 某个有流量的窗口找不到数据时段（上游此时同样报错）。
    """
    result = []
    for client in clients.values():
        starts = list(client.trace)
        for index, window_start in enumerate(starts):
            window_end = starts[index + 1] if index + 1 < len(starts) else float("inf")
            params = client.trace[window_start]
            if params is None or window_end <= start_s or window_start >= end_s:
                continue
            dataset_start = max((s for s in client.dataset if s <= window_start), default=None)
            if dataset_start is None:
                raise ValueError(f"client {client.client_id} 在 {window_start}s 有流量但没有长度分布")
            lo, hi = max(window_start, start_s), min(window_end, end_s)
            rate, _cv, pattern, shape, scale = params
            result.append(Window(client.client_id, lo - start_s, hi - lo, rate,
                                 (pattern, shape, scale), client.dataset[dataset_start]))
    return result


def _gap_mean(pattern: str, shape: float, scale: float) -> float:
    if pattern == "Gamma":
        return shape * scale
    if pattern == "Weibull":
        return scale * math.gamma(1.0 + 1.0 / shape)
    raise ValueError(f"未知到达模式 {pattern}")


def _draw_gaps(pattern: str, shape: float, scale: float, size: int,
               rng: np.random.RandomState) -> np.ndarray:
    if pattern == "Gamma":
        return rng.gamma(shape, scale, size=size)
    if pattern == "Weibull":
        return scale * rng.weibull(shape, size=size)
    raise ValueError(f"未知到达模式 {pattern}")


def _sample_arrivals(window: Window, target_rate: float, rng: np.random.RandomState) -> np.ndarray:
    """窗口内的平稳更新过程到达时刻（绝对秒），期望个数为 target_rate × 窗口长度。"""
    if target_rate <= 0:
        return np.empty(0)
    pattern, shape, scale = window.arrival
    # 间隔形状与 CV 取自该窗口的拟合分布，均值缩放到 1/λ。
    unit = 1.0 / (target_rate * _gap_mean(pattern, shape, scale))
    end = window.start_s + window.size_s
    batch = int(np.ceil(target_rate * window.size_s)) + _BURN_IN_GAPS
    gaps = _draw_gaps(pattern, shape, scale, batch, rng) * unit
    now = window.start_s - gaps[:_BURN_IN_GAPS].sum()
    times = []
    remaining = gaps[_BURN_IN_GAPS:]
    while True:
        for gap in remaining:
            now += gap
            if now >= end:
                return np.asarray([t for t in times if t >= window.start_s])
            times.append(now)
        remaining = _draw_gaps(pattern, shape, scale, batch, rng) * unit


def generate(clients: dict[int, Client], *, start_s: float, duration_s: float, rate_scale: float,
             seed: int, input_cap: int | None = None, output_cap: int | None = None
             ) -> tuple[list[Request], dict]:
    """生成 [0, duration_s) 内按到达时刻升序的请求表与截断统计。

    Args:
        start_s: 在 ServeGen 一天坐标（0 = 当天 0 点）上截取的起点。
        rate_scale: 各窗口目标总速率相对原始总速率的倍数，唯一的负载旋钮。
        input_cap / output_cap: 显式长度上限；None 表示保留原始长尾。
    """
    if duration_s <= 0 or rate_scale <= 0:
        raise ValueError("duration_s 与 rate_scale 必须为正")
    rng = np.random.RandomState(seed)
    selected = windows(clients, start_s, start_s + duration_s)
    total_rate: dict[float, float] = {}
    for window in selected:
        total_rate[window.start_s] = total_rate.get(window.start_s, 0.0) + window.rate
    raw: list[tuple[float, int, int, int]] = []
    for window in selected:
        if total_rate[window.start_s] == 0:
            continue
        # 目标总速率 = 原始总速率 × rate_scale，再按占比分给该 client，等价于 rate × rate_scale。
        times = _sample_arrivals(window, window.rate * rate_scale, rng)
        if len(times) == 0:
            continue
        quantiles = rng.random_sample(len(times))
        cdf_in = np.cumsum(window.dataset["input_tokens"])
        cdf_out = np.cumsum(window.dataset["output_tokens"])
        inputs = np.searchsorted(cdf_in, quantiles)
        outputs = np.searchsorted(cdf_out, quantiles)
        raw.extend(zip(times.tolist(), [window.client_id] * len(times), inputs.tolist(), outputs.tolist()))
    raw.sort(key=lambda item: item[0])

    requests = []
    stats = {"requests": len(raw), "input_truncated_requests": 0, "output_truncated_requests": 0,
             "raw_input_tokens": 0, "raw_output_tokens": 0, "input_tokens": 0, "output_tokens": 0,
             "clamped_to_one": 0}
    for arrival, client_id, raw_in, raw_out in raw:
        # 分布从 0 起算，0 长度请求在引擎里不可执行，按 1 计并单独统计。
        raw_in, raw_out = int(raw_in), int(raw_out)
        clamped = raw_in < 1 or raw_out < 1
        raw_in, raw_out = max(raw_in, 1), max(raw_out, 1)
        inp = min(raw_in, input_cap) if input_cap else raw_in
        out = min(raw_out, output_cap) if output_cap else raw_out
        stats["clamped_to_one"] += clamped
        stats["input_truncated_requests"] += inp < raw_in
        stats["output_truncated_requests"] += out < raw_out
        stats["raw_input_tokens"] += raw_in
        stats["raw_output_tokens"] += raw_out
        stats["input_tokens"] += inp
        stats["output_tokens"] += out
        requests.append(Request(arrival, client_id, inp, out, raw_in, raw_out))
    return requests, stats


SEGMENT_ALGORITHM = "servegen-segments-v1"


def generate_segments(clients: dict[int, Client], *, start_s: float, segments: list[tuple[float, float]], seed: int,
                      input_cap: int | None = None, output_cap: int | None = None) -> tuple[list[Request], dict]:
    """按分段速率生成连续的请求表：每段 ``(时长 s, rate_scale)``，段与段首尾相接。

    用于「平稳 → 洪峰 → 回落」这类负载：各段在 ServeGen 一天坐标上接着取时段，到达过程与长度
    分布仍来自原始参数，只有目标速率按段改变。每段用独立的派生 seed（``(seed * 1000 + 段下标) mod 2**32``，
    取模是因为 numpy `RandomState` 只接受 32 位 seed，批次 seed 是 8 位日期数），
    改一段的速率不会改变其他段的请求。段边界处更新过程重新预热（见 `_sample_arrivals`），
    所以边界两侧的到达互不相关，这是有意的：洪峰被建模成一次速率突变。

    Returns:
        按到达时刻升序的请求表（时刻以第一段起点为 0），以及截断统计与逐段的请求数。

    Raises:
        ValueError: 段表为空，或某段时长 / 速率不为正。
    """
    if not segments:
        raise ValueError("segments 不能为空")
    requests: list[Request] = []
    stats: dict = {"algorithm": SEGMENT_ALGORITHM, "segments": []}
    offset = 0.0
    for index, (duration_s, rate_scale) in enumerate(segments):
        if duration_s <= 0 or rate_scale <= 0:
            raise ValueError(f"第 {index} 段的时长与 rate_scale 必须为正：{(duration_s, rate_scale)}")
        part, part_stats = generate(clients, start_s=start_s + offset, duration_s=duration_s, rate_scale=rate_scale,
                                    seed=(seed * 1000 + index) % 2**32, input_cap=input_cap, output_cap=output_cap)
        requests.extend(Request(r.arrival_s + offset, r.client_id, r.input_tokens, r.output_tokens,
                                r.raw_input_tokens, r.raw_output_tokens) for r in part)
        for key, value in part_stats.items():
            stats[key] = stats.get(key, 0) + value
        stats["segments"].append({"start_s": offset, "duration_s": duration_s, "rate_scale": rate_scale,
                                  "requests": len(part)})
        offset += duration_s
    return requests, stats
