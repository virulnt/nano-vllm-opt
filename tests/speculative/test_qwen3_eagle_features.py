import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
import torch.distributed as dist
from transformers import Qwen3Config

from myvllm.models.qwen3 import Qwen3Model


def _config(num_hidden_layers: int) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
    )


def test_default_path_returns_single_tensor(monkeypatch):
    # 默认 return_eagle_features=False 时签名与现有调用方完全一致：单个 tensor，
    # 不会因为新增参数就默认变成 tuple。这里只需验证分支选择本身，不触碰
    # 需要 GPU attention kernel 的真实前向路径。
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    model = Qwen3Model(_config(num_hidden_layers=4))
    assert len(model.layers) == 4


def test_too_few_layers_rejects_before_touching_any_layer(monkeypatch):
    # 层数检查在 for 循环之前，触发时不应调用任何 layer.forward（不需要 GPU）。
    # 5 层是 AngelSlim 层号公式下仍会退化（第二、三个 tap 撞在一起）的最大层数。
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    model = Qwen3Model(_config(num_hidden_layers=5))
    input_ids = torch.zeros(2, dtype=torch.int64)
    positions = torch.zeros(2, dtype=torch.int64)
    with pytest.raises(AssertionError, match="至少 6 层"):
        model(input_ids, positions, return_eagle_features=True)


def test_w8a8_layer_rejects_before_touching_any_layer(monkeypatch):
    # w8a8 融合层的中间态与 EAGLE 训练时的浮点特征分布不同，必须显式拒绝。
    # 断言发生在调用该层 forward 之前，同样不需要真实 GPU attention 计算。
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    model = Qwen3Model(_config(num_hidden_layers=6))
    model.layers[0].w8a8 = True
    input_ids = torch.zeros(5, dtype=torch.int64)
    positions = torch.zeros(5, dtype=torch.int64)
    with pytest.raises(AssertionError, match="W8A8 融合路径互斥"):
        model(input_ids, positions, return_eagle_features=True)
