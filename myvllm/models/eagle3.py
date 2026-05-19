"""EAGLE-3 draft head（Stage A，非 engine 集成）。

只覆盖 chain 模式（``top_k=1`` 贪心单链，官方树形算法的合法退化，见
``.superpowers/specs/2026-07-30-eagle3-speculative-decoding-design.md``）。
draft 自身的 K/V（``prime``/``forward_chain`` 的 ``kv_cache`` 参数）由调用方
以普通 Python 局部变量持有、跨多次调用增量扩展，不接入 ``Sequence``/
``BlockManager`` 的分页生命周期，也不读写 ``myvllm.utils.context`` 的全局
``Context``——这是与本仓库 target 模型 attention 路径的刻意差异，因为 Stage A
只服务单序列，不需要分页 KV；但这份 KV **必须**跨 decode step 持久化并覆盖
真实历史，见 ``prime`` 的 docstring 与
``docs/findings/eagle3-chain-mode-stage-a-probe.md``——早期版本每次调用都从空
KV 起步是 accept length 恒为 1.0 的根因，不是"可选的简化"。

与 spec 3.2 节计划的一处偏离：MLP 没有复用 ``myvllm.models.llama.LlamaMLP``。
原因是 checkpoint 把 ``gate_proj``/``up_proj`` 存成两个独立张量，而
``LlamaMLP`` 内部用 ``MergedColumnParallelLinear`` 要求合并存储，直接复用
需要先做一次「拆分权重再合并加载」的映射，且会引入不必要的 TP-parallel
语义（本模型明确不做 TP）。这里改为三个独立 ``nn.Linear``，与 checkpoint
张量名 1:1 对应，加载更简单也更不容易出错。
"""
import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.rotary_embedding import get_rope

_CHECKPOINT_FIELDS = (
    "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
    "draft_vocab_size", "vocab_size", "intermediate_size", "hidden_act",
    "rms_norm_eps", "rope_theta", "max_position_embeddings",
)
# AngelSlim 血缘的 EAGLE-3 draft head 用固定 base=10000 的 RoPE，**不读** checkpoint
# config.json 里的 `rope_theta`：训练侧 `train/models/draft/llama_eagle3.py`
# 的 `_init_rope` 与推理侧 `inference/.../draft/llama3_eagle3.py` 都调用
# `LlamaRotaryEmbedding(head_dim, max_position_embeddings=...)` 而不传 `base`，
# 于是两侧都落在该类 `base=10000` 的默认值上（推理侧另有一层原因：其 `Eagle3Config`
# 根本不保存 `rope_theta`，`hasattr` 判定为 False）。checkpoint 里那个
# `rope_theta: 1000000` 是从 target Qwen3-4B 的配置抄下来的惰性字段，AngelSlim
# 自身从未读取；照它建 RoPE 会让 draft 的注意力与训练分布不一致。
# 该常量与 `config.rope_theta` 的分歧是有意的，验证见
# `results/system/speculative/report.md`。
_ANGELSLIM_DRAFT_ROPE_THETA = 10000.0
# 与目标模型必须一致的字段：不一致说明 draft head 与 target 不是配对训练的
# checkpoint，继续跑只会产出无意义的 draft。
_TARGET_MATCHED_FIELDS = ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim")


class Eagle3Attention(nn.Module):
    """EAGLE-3 draft head 的单层非对称注意力。

    qkv 输入宽度（``2*hidden``，token embedding ⊕ 融合特征拼接）、注意力头
    输出宽度（``num_heads*head_dim``）、o_proj 输出宽度（``hidden``）三者
    两两不等——现有 ``myvllm.models.llama.LlamaAttention`` 假设三者相等，
    不能直接套用（已用 checkpoint 实测张量形状确认，见 spec 3.2 节）。

    KV 由调用方以 ``(k_cache, v_cache)`` 显式传入/返回，形状
    ``(cached_len, num_kv_heads, head_dim)``；不做 TP，不经过分页 KV。
    """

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
        self.scaling = head_dim ** -0.5
        self.q_proj = nn.Linear(qkv_input_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(qkv_input_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(qkv_input_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, o_proj_out_size, bias=False)
        self.rotary_emb = get_rope(
            head_dim, rotary_dim=head_dim, max_position=max_position, base=rope_theta
        )

    def forward(
        self,
        x: torch.Tensor,
        position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: (1, qkv_input_size)。chain 模式每步只递推一个新位置，
        # 新 token 天然只能看见自己之前的位置，无需显式因果 mask。
        q = self.q_proj(x).view(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        positions = torch.tensor([position], device=x.device)
        q, k = self.rotary_emb(positions, q, k)
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=0)
            v = torch.cat([v_prev, v], dim=0)
        new_kv_cache = (k, v)
        rep = self.num_heads // self.num_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1)   # (kv_len, num_heads, head_dim)
        v_rep = v.repeat_interleave(rep, dim=1)
        q_ = q.transpose(0, 1)                    # (num_heads, 1, head_dim)
        k_ = k_rep.transpose(0, 1)                # (num_heads, kv_len, head_dim)
        v_ = v_rep.transpose(0, 1)
        scores = torch.matmul(q_, k_.transpose(-1, -2)) * self.scaling  # (num_heads,1,kv_len)
        probs = torch.softmax(scores.float(), dim=-1).to(v_.dtype)
        out = torch.matmul(probs, v_)             # (num_heads, 1, head_dim)
        out = out.transpose(0, 1).reshape(1, -1)  # (1, num_heads*head_dim)
        return self.o_proj(out), new_kv_cache


class Eagle3MLP(nn.Module):
    """标准 SwiGLU，三个独立 Linear，命名与 checkpoint 张量 1:1 对应。"""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str) -> None:
        super().__init__()
        assert hidden_act == "silu"
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DraftModel(nn.Module):
    """EAGLE-3 chain 模式 draft head。

    ``embed_tokens`` 是对 target 模型 ``embed_tokens`` 的引用（同一
    ``nn.Embedding`` 对象），checkpoint 本身不携带独立词嵌入权重，构造时
    不得新建或拷贝该权重。
    """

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
        self.embed_tokens = target_embed_tokens
        self.fc = nn.Linear(hidden * 3, hidden, bias=False)
        self.hidden_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.input_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.self_attn = Eagle3Attention(
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            qkv_input_size=hidden * 2,
            o_proj_out_size=hidden,
            rope_theta=rope_theta,
            max_position=config.max_position_embeddings,
        )
        self.post_attention_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.mlp = Eagle3MLP(hidden, config.intermediate_size, config.hidden_act)
        self.norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(hidden, config.draft_vocab_size, bias=False)
        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(config.vocab_size, dtype=torch.bool))

    def _midlayer_step(
        self,
        residual_seed: torch.Tensor,
        emb_input: torch.Tensor,
        position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """一次 EAGLE-3 midlayer 前向：attention 输入 = ``cat([input_layernorm
        (emb_input), hidden_norm(residual_seed)])``（官方 ``LlamaDecoderLayeremb``
        顺序），随后走标准 attn-residual + MLP-residual。``residual_seed`` 由
        调用方决定语义——真实历史位置传 ``fc(该位置融合特征)``，draft 自身递推
        的未验证未来位置传上一步的完整 midlayer 输出（无真实融合特征可用）；
        两者共享同一段代码是因为官方实现对两种位置一视同仁地跑同一个 layer，
        差异只在"residual 从哪来"。被 ``prime`` 与 ``forward_chain`` 共用。
        """
        residual = residual_seed
        a = self.hidden_norm(residual_seed)
        b = self.input_layernorm(emb_input)
        attn_in = torch.cat([b, a], dim=-1)
        attn_out, kv_cache = self.self_attn(attn_in, position=position, kv_cache=kv_cache)
        h = residual + attn_out
        residual2 = h
        h = residual2 + self.mlp(self.post_attention_layernorm(h))
        return h, kv_cache

    @torch.no_grad()
    def prime(
        self,
        fused_features_seq: torch.Tensor,
        token_ids_seq: torch.Tensor | list[int],
        start_position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """用一段真实历史扩展持久 ``kv_cache``，不产出预测。

        修复 Stage A 探测负面结果的根因：draft 的单层 self-attention 若每次
        调用都从空 ``kv_cache`` 起步（旧版 ``forward_chain`` 行为），就永远看
        不到 seed 位置之前的任何上下文，只能在 ≤k 个位置的窗口内自问自答——
        对照官方 ``eagle/model/utils.py`` (``initialize_tree``/
        ``update_inference_inputs``) 与 ``cnets.py Model.topK_genrate``：
        真实历史（无论是 prefill 的整段 prompt 还是此前 decode 步已接受的
        token）总是先经过与本方法等价的处理，让 ``stable_kv`` 覆盖从序列开头
        到当前位置的完整上下文，``forward_chain`` 的 seed 步骤只是这条链上的
        最后一步。详见 ``docs/findings/eagle3-chain-mode-stage-a-probe.md``。

        ``fused_features_seq[p]``/``token_ids_seq[p]`` 是"预测关系"配对，不是
        同位置配对：``fused_features_seq[p]`` 是 target 处理完某个真实位置
        （记为 q）之后的 tap，``token_ids_seq[p]`` 是位置 ``q+1`` 的真实 token
        id——与 ``forward_chain`` 的 ``fused_features``/``last_token_id`` 配对
        惯例完全一致（那里 ``fused_features`` 同样来自 ``last_token_id`` 自身
        位置的前一个 tap，见其 docstring）。``start_position``：
        ``token_ids_seq[0]``（不是 ``fused_features_seq[0]``）的绝对序列位置，
        因为这才是每步 RoPE 实际编码的位置。返回扩展后的 ``kv_cache``；
        ``L == 0`` 时原样返回传入值（允许调用方无脑传空历史，不必自己判空）。
        """
        if fused_features_seq.size(0) == 0:
            return kv_cache
        device = self.fc.weight.device
        if not torch.is_tensor(token_ids_seq):
            token_ids_seq = torch.tensor(token_ids_seq, device=device, dtype=torch.long)
        fused = self.fc(fused_features_seq.to(device))   # (L, hidden)，每个真实位置各自一次
        for p in range(fused.size(0)):
            emb = self.embed_tokens(token_ids_seq[p].view(1).to(device))
            _, kv_cache = self._midlayer_step(fused[p : p + 1], emb, start_position + p, kv_cache)
        return kv_cache

    @torch.no_grad()
    def forward_chain(
        self,
        fused_features: torch.Tensor,
        last_token_id: torch.Tensor | int,
        k: int,
        start_position: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[list[int], tuple[torch.Tensor, torch.Tensor]]:
        """chain 模式（top_k=1 贪心单链）产出 k 个真实词表 token id。

        ``fused_features``：``(1, 3*hidden_size)``，来自 target
        ``Qwen3Model.forward(..., return_eagle_features=True)`` 的融合特征。
        这是"预测关系"配对，不是同位置配对：``fused_features`` 是 target 处理
        完 ``start_position - 1`` 之后的 tap（即那次前向"最新产出"的融合特征），
        ``last_token_id`` 是 ``start_position`` 位置的真实 token id——两者天然
        差一个位置，因为 ``fused_features`` 总是来自"已经发生过的"target 前向，
        而 ``last_token_id`` 可能是刚基于那次前向采样/验证出来的新 token，
        其自身的 target 前向要到下一步验证时才会真正发生。

        ``kv_cache``：调用方（通常是 ``prime()`` 的返回值）持有的、覆盖 seed
        位置之前全部真实历史的持久 KV；默认 ``None`` 等价于"无历史"，只应在
        独立单测/数值 oracle 里使用——生产调用路径必须先 ``prime()``，否则
        重现 accept length 恒为 1.0 的已知根因（见 ``prime`` 的 docstring）。
        本次调用对 ``i>=1``（draft 自身递推、未经验证的未来位置）产生的 KV
        增长只存在于局部变量，不回传：那些 token 可能被验证阶段拒绝，一旦
        混入持久 KV 就会用错误上下文污染后续所有步骤。

        ``start_position``：``last_token_id`` 在真实序列里的绝对位置（RoPE
        用），与官方 EAGLE ``cnets.py topK_genrate`` 的 ``len_posi`` 绝对位置
        惯例一致。

        返回 ``(drafts, seed_kv_cache)``：``seed_kv_cache`` 只包含到
        ``start_position``（seed 位置本身）为止的真实 KV，供调用方作为下一次
        ``prime``/``forward_chain`` 调用的起点。
        """
        assert k >= 1
        device = self.fc.weight.device
        if not torch.is_tensor(last_token_id):
            last_token_id = torch.tensor([last_token_id], device=device, dtype=torch.long)
        h = self.fc(fused_features.to(device))          # (1, hidden)，只算一次
        t = last_token_id.view(1).to(device)
        drafts: list[int] = []
        seed_kv_cache = kv_cache
        for i in range(k):
            emb = self.embed_tokens(t)                   # (1, hidden)
            h, kv_cache = self._midlayer_step(h, emb, start_position + i, kv_cache)
            if i == 0:
                seed_kv_cache = kv_cache
            logits = self.lm_head(self.norm(h))           # (1, draft_vocab_size)
            draft_id = logits.argmax(dim=-1)               # (1,)，贪心 top-1
            true_id = draft_id + self.d2t[draft_id]        # 映射回真实词表 id
            drafts.append(int(true_id.item()))
            t = true_id
        return drafts, seed_kv_cache


def _read_checkpoint_config(path: str) -> dict:
    config_path = os.path.join(path, "config.json")
    with open(config_path, encoding="utf-8") as handle:
        return json.load(handle)


def load_eagle3_checkpoint(
    path: str,
    target_hf_config,
    target_embed_tokens: nn.Embedding,
) -> Eagle3DraftModel:
    """加载 EAGLE-3 draft checkpoint（如 ``AngelSlim/Qwen3-4B_eagle3``）。

    只做 1:1 命名映射（``fc``/``midlayer.*``/``lm_head``/``d2t``/``t2d``），
    不复用 ``myvllm.utils.loader.load_model`` 的 ``packed_modules_mapping``
    合并映射——checkpoint 本身未合并存储，复用反而引入不必要的转换风险。
    """
    from safetensors.torch import load_file

    raw_config = _read_checkpoint_config(path)
    for key in _TARGET_MATCHED_FIELDS:
        target_value = getattr(target_hf_config, key)
        checkpoint_value = raw_config.get(key)
        assert checkpoint_value == target_value, (
            f"EAGLE-3 checkpoint {key}={checkpoint_value!r} 与目标模型 {key}={target_value!r} 不一致"
        )
    config = SimpleNamespace(**{k: raw_config[k] for k in _CHECKPOINT_FIELDS})
    model = Eagle3DraftModel(config, target_embed_tokens)

    tensors = load_file(os.path.join(path, "model.safetensors"))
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
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # embed_tokens 是引用而非本 state_dict 的一部分，是唯一预期的 missing key；
    # 出现其它 missing/unexpected 说明 checkpoint 命名或本模型结构对不上，必须显式报错。
    unexpected_missing = [k for k in missing if not k.startswith("embed_tokens.")]
    assert not unexpected_missing, f"权重加载缺失: {unexpected_missing}"
    assert not unexpected, f"权重加载出现未识别 tensor: {unexpected}"
    return model
