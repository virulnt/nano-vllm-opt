"""eval harness 纯函数测试（不需模型）。

运行: pytest tests/test_eval_harness.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.eval_harness import output_equal


def test_output_equal_basic():
    assert output_equal("a b c", "a b c") is True
    assert output_equal("a b c", "a b d") is False
    assert output_equal("", "") is True
