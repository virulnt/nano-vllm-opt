import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from myvllm.models.qwen3 import eagle3_tap_indices


def _angelslim_reference(num_layers: int) -> tuple[int, int, int]:
    """独立复算 AngelSlim target wrapper 的默认层号，不复用被测实现的表达式。

    直接照抄 ``get_hidden_states_and_logits`` 的写法：先取 HF
    ``output_hidden_states`` 的长度，再套默认 ids 与 ``embed_offset``。
    """
    out_hidden_nums = num_layers + 1
    ids = [1, out_hidden_nums // 2 - 1, out_hidden_nums - 4]
    embed_offset = 1
    return tuple(index + embed_offset for index in ids)


@pytest.mark.parametrize("num_layers", [6, 12, 28, 32, 36, 48, 64])
def test_tap_indices_match_angelslim_training_recipe(num_layers):
    assert eagle3_tap_indices(num_layers) == _angelslim_reference(num_layers)


def test_qwen3_4b_tap_indices_are_layer_inputs_2_18_34():
    # Qwen3-4B 有 36 层；这是本项目实际使用的 checkpoint 对应的具体取值，
    # 单独钉住以免通用公式被改动时无声漂移。
    assert eagle3_tap_indices(36) == (2, 18, 34)


def test_tap_indices_differ_from_sglang_convention():
    # sglang Qwen3Model 用 {2, N//2, N-3}，高层 tap 早一层。两者对 36 层只差
    # 第三个 tap，正是 Stage A 基线读错特征的地方，必须保持可区分。
    num_layers = 36
    sglang = (2, num_layers // 2, num_layers - 3)
    assert eagle3_tap_indices(num_layers) != sglang
    assert eagle3_tap_indices(num_layers)[2] == sglang[2] + 1


def test_too_few_layers_rejected_instead_of_returning_overlapping_taps():
    with pytest.raises(AssertionError, match="至少 6 层"):
        eagle3_tap_indices(5)
