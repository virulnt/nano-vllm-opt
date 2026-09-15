"""Qwen3.5 自带的 MTP（multi-token prediction）draft 层。

结构与 HF ``mtp.*`` 张量一一对应：``pre_fc_norm_embedding(embed(token_{p+1}))`` 与
``pre_fc_norm_hidden(hidden_p)`` 拼接后经 ``fc`` 降回 hidden，走一层与主模型同构的
full-attention decoder layer，再经 ``norm`` 得到预测 ``token_{p+2}`` 的隐藏态。
``embed_tokens`` 与 ``lm_head`` 复用目标模型的同一份权重，不在本模块注册参数。

MTP 权重是独立的 BF16 产物（见 ``myvllm/quant/mtp_artifact.py``），主模型即便是 FP8
W8A8，MTP 层也按浮点构造：构造期间把进程级量化模式临时置空。
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import ClassVar

import torch
from torch import nn

from myvllm.layers import linear
from myvllm.layers.linear import ColumnParallelLinear
from myvllm.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm


@contextmanager
def _floating_construction():
    """在块内构造的 Linear / RMSNorm 一律按浮点执行方案，退出时恢复进程级量化模式。"""
    saved = linear._QUANT_MODE
    linear.set_quant_mode(None)
    try:
        yield
    finally:
        linear.set_quant_mode(saved)


class Qwen3_5MTP(nn.Module):
    """单层 MTP draft；``forward`` 返回已过 ``mtp.norm`` 的隐藏态，logits 由目标 ``lm_head`` 计算。"""

    packed_modules_mapping: ClassVar[dict[str, tuple[str, int]]] = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config) -> None:
        super().__init__()
        num_layers = getattr(config, "mtp_num_hidden_layers", 0)
        if num_layers != 1:
            raise ValueError(f"只支持 mtp_num_hidden_layers=1，当前 {num_layers}")
        hidden = config.hidden_size
        # MTP 层固定为 full attention；复用主模型 decoder layer 时只替换它看到的层类型表。
        layer_config = copy.copy(config)
        layer_config.layer_types = ["full_attention"]
        with _floating_construction():
            self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, config.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, config.rms_norm_eps)
            self.fc = ColumnParallelLinear(2 * hidden, hidden, bias=False)
            self.layers = nn.ModuleList([Qwen3_5DecoderLayer(layer_config, 0)])
            self.norm = Qwen3_5RMSNorm(hidden, config.rms_norm_eps)

    @staticmethod
    def map_checkpoint_weight_name(name: str) -> str | None:
        """``mtp.X`` → ``X``；产物里只有 ``mtp.*``，其余名字视为不属于本模块。"""
        return name[len("mtp.") :] if name.startswith("mtp.") else None

    def forward(
        self,
        input_embeds: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """``input_embeds``/``hidden_states``: ``(tokens, hidden)``，第 i 行是位置 ``positions[i]`` 的
        token embedding 与目标模型在 ``positions[i] - 1`` 的最终隐藏态。"""
        fused = torch.cat(
            (self.pre_fc_norm_embedding(input_embeds), self.pre_fc_norm_hidden(hidden_states)),
            dim=-1,
        )
        hidden_states, residual = self.layers[0](positions, self.fc(fused), None)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
