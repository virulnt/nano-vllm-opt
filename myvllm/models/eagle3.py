"""EAGLE-3 chain draft head 与 checkpoint 加载。"""

import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.rotary_embedding import get_rope

_CHECKPOINT_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "draft_vocab_size",
    "vocab_size",
    "intermediate_size",
    "hidden_act",
    "rms_norm_eps",
    "rope_theta",
    "max_position_embeddings",
)

# AngelSlim EAGLE-3 draft 训练/推理均使用固定 RoPE base=10000。
_ANGELSLIM_DRAFT_ROPE_THETA = 10000.0

_TARGET_MATCHED_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
)


class Eagle3Attention(nn.Module):
    """EAGLE-3 单层 attention，KV 由调用方显式持有。"""

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        qkv_input_size: int,
        o_proj_out_size: int,
        rope_theta: float,
        max_position: int,
    ) -> None:
        super().__init__()
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        self.q_proj = nn.Linear(
            qkv_input_size,
            num_heads * head_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            qkv_input_size,
            num_kv_heads * head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            qkv_input_size,
            num_kv_heads * head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            num_heads * head_dim,
            o_proj_out_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            head_dim,
            rotary_dim=head_dim,
            max_position=max_position,
            base=rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        q = self.q_proj(x).view(
            -1,
            self.num_heads,
            self.head_dim,
        )
        k = self.k_proj(x).view(
            -1,
            self.num_kv_heads,
            self.head_dim,
        )
        v = self.v_proj(x).view(
            -1,
            self.num_kv_heads,
            self.head_dim,
        )

        positions = torch.tensor(
            [position],
            device=x.device,
        )
        q, k = self.rotary_emb(
            positions,
            q,
            k,
        )

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=0)
            v = torch.cat([v_prev, v], dim=0)

        new_kv_cache = (k, v)

        rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)

        scores = (
            torch.matmul(
                q,
                k.transpose(-1, -2),
            )
            * self.scaling
        )
        probs = torch.softmax(
            scores.float(),
            dim=-1,
        ).to(v.dtype)

        out = torch.matmul(probs, v)
        out = out.transpose(0, 1).reshape(1, -1)
        return self.o_proj(out), new_kv_cache


class Eagle3MLP(nn.Module):
    """SwiGLU MLP。"""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        assert hidden_act == "silu"

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DraftModel(nn.Module):
    """EAGLE-3 chain draft head。"""

    def __init__(
        self,
        config: SimpleNamespace,
        target_embed_tokens: nn.Embedding,
        rope_theta: float = _ANGELSLIM_DRAFT_ROPE_THETA,
    ) -> None:
        super().__init__()

        hidden = config.hidden_size
        self.hidden_size = hidden
        self.draft_vocab_size = config.draft_vocab_size

        # Draft checkpoint 不带 embedding，直接共享 target embedding。
        self.embed_tokens = target_embed_tokens

        self.fc = nn.Linear(
            hidden * 3,
            hidden,
            bias=False,
        )
        self.hidden_norm = RMSNorm(
            hidden,
            eps=config.rms_norm_eps,
        )
        self.input_layernorm = RMSNorm(
            hidden,
            eps=config.rms_norm_eps,
        )
        self.self_attn = Eagle3Attention(
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            qkv_input_size=hidden * 2,
            o_proj_out_size=hidden,
            rope_theta=rope_theta,
            max_position=config.max_position_embeddings,
        )
        self.post_attention_layernorm = RMSNorm(
            hidden,
            eps=config.rms_norm_eps,
        )
        self.mlp = Eagle3MLP(
            hidden,
            config.intermediate_size,
            config.hidden_act,
        )
        self.norm = RMSNorm(
            hidden,
            eps=config.rms_norm_eps,
        )
        self.lm_head = nn.Linear(
            hidden,
            config.draft_vocab_size,
            bias=False,
        )

        self.register_buffer(
            "d2t",
            torch.zeros(
                config.draft_vocab_size,
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "t2d",
            torch.zeros(
                config.vocab_size,
                dtype=torch.bool,
            ),
        )

    def _midlayer_step(
        self,
        residual_seed: torch.Tensor,
        emb_input: torch.Tensor,
        position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """执行一次 EAGLE-3 midlayer。"""
        residual = residual_seed
        hidden = self.hidden_norm(residual_seed)
        emb = self.input_layernorm(emb_input)
        attn_in = torch.cat(
            [emb, hidden],
            dim=-1,
        )

        attn_out, kv_cache = self.self_attn(
            attn_in,
            position=position,
            kv_cache=kv_cache,
        )
        h = residual + attn_out
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h, kv_cache

    @torch.no_grad()
    def prime(
        self,
        fused_features_seq: torch.Tensor,
        token_ids_seq: torch.Tensor | list[int],
        start_position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """用真实历史扩展持久 draft KV cache。"""
        if fused_features_seq.size(0) == 0:
            return kv_cache

        device = self.fc.weight.device

        if not torch.is_tensor(token_ids_seq):
            token_ids_seq = torch.tensor(
                token_ids_seq,
                device=device,
                dtype=torch.long,
            )

        fused = self.fc(fused_features_seq.to(device))

        for p in range(fused.size(0)):
            emb = self.embed_tokens(token_ids_seq[p].view(1).to(device))
            _, kv_cache = self._midlayer_step(
                fused[p : p + 1],
                emb,
                start_position + p,
                kv_cache,
            )

        return kv_cache

    @torch.no_grad()
    def forward_chain(
        self,
        fused_features: torch.Tensor,
        last_token_id: torch.Tensor | int,
        k: int,
        start_position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        list[int],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """贪心生成 k 个 draft token。"""
        assert k >= 1

        device = self.fc.weight.device
        if not torch.is_tensor(last_token_id):
            last_token_id = torch.tensor(
                [last_token_id],
                device=device,
                dtype=torch.long,
            )

        h = self.fc(fused_features.to(device))
        token = last_token_id.view(1).to(device)
        drafts: list[int] = []

        # 只持久化 seed 位置的真实 KV；后续 draft token 尚未验证。
        seed_kv_cache = kv_cache

        for i in range(k):
            emb = self.embed_tokens(token)
            h, kv_cache = self._midlayer_step(
                h,
                emb,
                start_position + i,
                kv_cache,
            )

            if i == 0:
                seed_kv_cache = kv_cache

            logits = self.lm_head(self.norm(h))
            draft_id = logits.argmax(dim=-1)
            true_id = draft_id + self.d2t[draft_id]

            drafts.append(int(true_id.item()))
            token = true_id

        return drafts, seed_kv_cache


def _read_checkpoint_config(path: str) -> dict:
    config_path = os.path.join(
        path,
        "config.json",
    )
    with open(
        config_path,
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def load_eagle3_checkpoint(
    path: str,
    target_hf_config,
    target_embed_tokens: nn.Embedding,
) -> Eagle3DraftModel:
    """加载 EAGLE-3 draft checkpoint。"""
    from safetensors.torch import load_file

    raw_config = _read_checkpoint_config(path)

    # Draft 与 target 的核心 attention geometry 必须匹配。
    for key in _TARGET_MATCHED_FIELDS:
        target_value = getattr(
            target_hf_config,
            key,
        )
        checkpoint_value = raw_config.get(key)

        assert checkpoint_value == target_value, (
            f"EAGLE-3 checkpoint {key}={checkpoint_value!r} 与目标模型 {key}={target_value!r} 不一致"
        )

    config = SimpleNamespace(**{key: raw_config[key] for key in _CHECKPOINT_FIELDS})
    model = Eagle3DraftModel(
        config,
        target_embed_tokens,
    )

    tensors = load_file(
        os.path.join(
            path,
            "model.safetensors",
        )
    )
    state_dict = {
        "fc.weight": tensors["fc.weight"],
        "hidden_norm.weight": tensors["midlayer.hidden_norm.weight"],
        "input_layernorm.weight": tensors["midlayer.input_layernorm.weight"],
        "self_attn.q_proj.weight": tensors["midlayer.self_attn.q_proj.weight"],
        "self_attn.k_proj.weight": tensors["midlayer.self_attn.k_proj.weight"],
        "self_attn.v_proj.weight": tensors["midlayer.self_attn.v_proj.weight"],
        "self_attn.o_proj.weight": tensors["midlayer.self_attn.o_proj.weight"],
        "post_attention_layernorm.weight": tensors["midlayer.post_attention_layernorm.weight"],
        "mlp.gate_proj.weight": tensors["midlayer.mlp.gate_proj.weight"],
        "mlp.up_proj.weight": tensors["midlayer.mlp.up_proj.weight"],
        "mlp.down_proj.weight": tensors["midlayer.mlp.down_proj.weight"],
        "norm.weight": tensors["norm.weight"],
        "lm_head.weight": tensors["lm_head.weight"],
        "d2t": tensors["d2t"],
        "t2d": tensors["t2d"],
    }

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False,
    )

    # embed_tokens 来自 target，是唯一允许缺失的权重。
    unexpected_missing = [key for key in missing if not key.startswith("embed_tokens.")]
    assert not unexpected_missing, f"权重加载缺失: {unexpected_missing}"
    assert not unexpected, f"权重加载出现未识别 tensor: {unexpected}"

    return model
