"""基线矩阵的渲染口径：失败格必须区分真 OOM 与其它失败。"""
import pytest

from tests.benchmarks.perf_matrix import failure_mark, format_matrix


@pytest.mark.parametrize("status", [
    "oom:OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')",
    "oom:RuntimeError('CUDA out of memory')",
])
def test_real_cuda_oom_is_marked_oom(status):
    assert failure_mark(status) == "OOM"


def test_capacity_assertion_is_not_marked_oom():
    """`assert scheduled_seqs` 是"池装不下这条序列"，此时显存还剩不少。"""
    assert failure_mark("oom:AssertionError()") == "失败"


def test_format_matrix_distinguishes_failure_kinds_and_missing_metrics():
    matrix = {
        "a": {
            2048: {"status": "ok", "kv_tokens_capacity": 13280,
                   "tpot_steady_mean_s": 0.0244},
            4096: {"status": "oom:AssertionError()"},
            8192: {"status": "oom:OutOfMemoryError('CUDA out of memory')"},
        },
    }
    table = format_matrix(matrix, [2048, 4096, 8192])
    capacity_row = [
        line for line in table.splitlines() if line.startswith("| a |")
    ][0]
    assert capacity_row == "| a | 13,280 | 失败 | OOM |"


def test_format_matrix_leaves_dash_for_metric_without_samples():
    """跑成功但没产出该指标（只出 1 个 token 时没有 TPOT 间隔）不算失败。"""
    matrix = {"a": {2048: {"status": "ok", "kv_tokens_capacity": 16,
                           "tpot_steady_mean_s": None}}}
    rows = [line for line in format_matrix(matrix, [2048]).splitlines()
            if line.startswith("| a |")]
    assert rows[0] == "| a | 16 |"          # KV 池容量有值
    assert rows[-1] == "| a | — |"          # 逐 token 延迟无样本
