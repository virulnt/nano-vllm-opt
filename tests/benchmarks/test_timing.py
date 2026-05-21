import math

import pytest

from tests.benchmarks.timing import measure_cuda_us, summarize_samples_us


def test_summarize_samples_uses_nearest_rank_percentiles() -> None:
    stats = summarize_samples_us([1.0, 2.0, 100.0])

    assert stats.samples_us == (1.0, 2.0, 100.0)
    assert stats.median_us == 2.0
    assert stats.p90_us == 100.0


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [math.nan],
        [math.inf],
        [-1.0],
    ],
)
def test_summarize_samples_rejects_invalid_timings(samples: list[float]) -> None:
    with pytest.raises(ValueError, match="samples_us"):
        summarize_samples_us(samples)


@pytest.mark.parametrize("repeats", [0, -1])
def test_measure_cuda_rejects_non_positive_repeats_before_using_cuda(
    repeats: int,
) -> None:
    with pytest.raises(ValueError, match="repeats"):
        measure_cuda_us(lambda: None, warmup=0, repeats=repeats)
