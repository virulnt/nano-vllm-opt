import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from myvllm.layers.activation import SiluAndMul
from myvllm.layers.attention import Attention
from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from myvllm.layers.rotary_embedding import get_rope
from myvllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from myvllm.utils.context import get_context


_DECODE_QKV_PREPROCESS_BACKEND = "unfused"


def fused_qk_norm_rope_quant_store(*args, **kwargs):
    """延迟导入 native wrapper，避免 operator → myvllm → model 的初始化环。"""
    from operators.kv_cache.cuda import fused_qk_norm_rope_quant_store as impl

    return impl(*args, **kwargs)


def set_decode_qkv_preprocess_backend(backend: str) -> None:
    """设置后续构造 Qwen3Attention 时捕获的 decode 前处理 backend。"""
    if backend not in ("unfused", "cuda"):
        raise ValueError(f"未知 decode QKV preprocess backend: {backend!r}")
    global _DECODE_QKV_PREPROCESS_BACKEND
    _DECODE_QKV_PREPROCESS_BACKEND = backend


def get_decode_qkv_preprocess_backend() -> str:
    """返回后续 Qwen3Attention 构造期使用的 backend。"""
    return _DECODE_QKV_PREPROCESS_BACKEND


class Qwen3Attention(nn.Module):
    """Tensor-parallel Qwen3 GQA block over flattened token-major activations.

    无 QKV bias 的模型在 RoPE 前应用 Q/K RMSNorm；W8A8 路径可直接消费上游
    RMSNorm 产生的 A8，输出投影仍复用通用 row-parallel 收敛路径。
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias
        self.decode_qkv_preprocess_backend = get_decode_qkv_preprocess_backend()

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        return self._forward_qkv(positions, qkv)

    def forward_quantized(
        self,
        positions: torch.Tensor,
        hidden_states_q: torch.Tensor,
        hidden_states_scale: torch.Tensor,
    ) -> torch.Tensor:
        """消费 RMSNorm 直接产生的 A8；o_proj 暂保留通用动态 A8。"""
        qkv = self.qkv_proj.forward_quantized(
            hidden_states_q, hidden_states_scale
        )
        return self._forward_qkv(positions, qkv)

    def _forward_qkv(
        self, positions: torch.Tensor, qkv: torch.Tensor
    ) -> torch.Tensor:
        context = get_context()
        if (
            getattr(self, "decode_qkv_preprocess_backend", "unfused") == "cuda"
            and not context.is_prefill
        ):
            storage = self.attn._storage()
            if storage.k_scale_cache is None or storage.v_scale_cache is None:
                raise RuntimeError("CUDA decode QK preprocess 要求量化 KV scale cache")
            q = fused_qk_norm_rope_quant_store(
                qkv,
                positions,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                self.rotary_emb.cos_sin_cache,
                context.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                score_sum=storage.score_sum,
                layer_id=storage.layer_id,
            )
            o = self.attn.decode_cached(q)
            return self.o_proj(o.flatten(1, -1))

        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MLP(nn.Module):
    """支持 FP 与 producer-fused W8A8 两条路径的 SwiGLU MLP。"""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x

    def forward_quantized(
        self, x_q: torch.Tensor, x_scale: torch.Tensor
    ) -> torch.Tensor:
        """消费 post-attention RMSNorm 的 A8，并融合 MLP producer。"""
        gate_up = self.gate_up_proj.forward_quantized(x_q, x_scale)
        down_q, down_scale = self.act_fn.forward_quantized(gate_up)
        return self.down_proj.forward_quantized(down_q, down_scale)


class Qwen3DecoderLayer(nn.Module):
    """在 FP 与 W8A8 producer-fused 数据流间显式分派的 decoder layer。

    两条路径共享同一 residual 语义；融合路径只消除中间 FP 激活的写回与再次量化，
    不改变层的数学结构。
    """

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.w8a8 = self.self_attn.qkv_proj.producer_fused

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.w8a8:
            if residual is None:
                hidden_q, hidden_scale = self.input_layernorm.forward_quantized(
                    hidden_states
                )
                residual = hidden_states
            else:
                hidden_q, hidden_scale, residual = (
                    self.input_layernorm.forward_quantized(hidden_states, residual)
                )
            hidden_states = self.self_attn.forward_quantized(
                positions, hidden_q, hidden_scale
            )
            hidden_q, hidden_scale, residual = (
                self.post_attention_layernorm.forward_quantized(
                    hidden_states, residual
                )
            )
            hidden_states = self.mlp.forward_quantized(hidden_q, hidden_scale)
            return hidden_states, residual
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def eagle3_tap_indices(num_layers: int) -> tuple[int, int, int]:
    """AngelSlim EAGLE-3 训练侧的 low/mid/high 特征层号（按层**输入**取样）。

    复刻 ``train/models/target/target_model_wrapper.py`` 的默认取法：HF
    ``output_hidden_states`` 长度为 ``num_layers + 1``，默认
    ``aux_hidden_states_layer_ids = [1, len // 2 - 1, len - 4]``，再统一加
    ``embed_offset = 1``。代入 ``len = num_layers + 1`` 即得下面三个下标；HF 的
    ``hidden_states[k]`` 就是第 ``k`` 层的输入。

    Args:
        num_layers: target 模型的 decoder layer 数。

    Returns:
        升序的三个层号，含义是「进入该层前的完整残差流」。

    Raises:
        AssertionError: 层数太少，三个 tap 会重叠或越界。
    """
    assert num_layers >= 6, (
        f"EAGLE-3 特征暴露要求至少 6 层，当前 {num_layers} 层无法取到三个不重叠的 tap"
    )
    indices = (2, (num_layers + 1) // 2, num_layers - 2)
    assert indices[0] < indices[1] < indices[2], f"tap 层号必须严格递增：{indices}"
    return indices


class Qwen3Model(nn.Module):
    """仅返回最终 hidden states 的 Qwen3 decoder 主干。"""

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        return_eagle_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """``return_eagle_features=True`` 额外返回 EAGLE-3 draft head 需要的
        3 层融合特征：在 idx∈{2, (N+1)//2, N-2} 层的**输入**（即前一层完整残差流
        输出，取 ``hidden_states + residual``，而不是 fused pre-norm 惯例下
        尚未并入 residual 的 delta）处取样，按 idx 升序拼接成
        ``(seq, 3*hidden_size)``。

        层号必须复刻**训练该 draft checkpoint 时**的取法，而不是某个通用惯例：
        本项目用的 AngelSlim ``Qwen3-4B_eagle3`` 由
        ``train/models/target/target_model_wrapper.py`` 训练，其默认
        ``aux_hidden_states_layer_ids = [1, len(hidden_states)//2 - 1,
        len(hidden_states) - 4]`` 再统一加 ``embed_offset=1``，落到 HF
        ``output_hidden_states`` 的下标 ``[2, (N+1)//2, N-2]``；HF 的
        ``hidden_states[k]`` 就是第 ``k`` 层的输入，因此与这里的取样点一一对应。
        sglang ``Qwen3Model`` 用的是 ``{2, N//2, N-3}``，高层 tap 比 AngelSlim
        早一层，只适用于按 sglang recipe 训练的 head；两者混用会让 draft 读到
        训练时没见过的特征分布，实测会明显拖累接受率。``hidden_states + residual``
        的写法与 sglang 一致，这一层没有分歧。默认 False 时零额外开销，
        现有调用方（CUDA graph、W8A8 fused/unfused）行为不变。

        W8A8 融合层的中间态是量化前/后混合表示，与 EAGLE checkpoint 训练时
        用的浮点 hidden states 分布不同，两者组合会静默产出错误特征，故显式拒绝。
        """
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        taps = []
        tap_indices: set[int] = set()
        if return_eagle_features:
            tap_indices = set(eagle3_tap_indices(len(self.layers)))
        for idx, layer in enumerate(self.layers):
            if idx in tap_indices:
                # decoder layer 返回的 hidden_states 是尚未并入 residual 的
                # attn+mlp 融合 delta（fused pre-norm 惯例），真正的"该层输入"
                # 残差流值需要把它加回 residual 才是训练时看到的浮点特征——
                # 不能直接拿 hidden_states 当作该层输入。用 delta 或
                # input_layernorm 输出替代完整残差流都实测更差。取「完整残差流」这一点
                # 上 sglang Qwen3Model 与 AngelSlim 一致（前者同样显式写
                # `hidden_states + residual`），有分歧的只是上面 docstring 说的层号。
                taps.append(hidden_states + residual if residual is not None else hidden_states)
            if return_eagle_features:
                assert not layer.w8a8, "EAGLE-3 特征暴露与 W8A8 融合路径互斥：量化中间态不是训练时的浮点特征分布"
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        if not return_eagle_features:
            return hidden_states
        fused = torch.cat(taps, dim=-1)
        return hidden_states, fused


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 主干与词表并行 LM head 的推理封装。

    checkpoint 中独立的 q/k/v 与 gate/up 参数通过 ``packed_modules_mapping``
    加载到融合层；``lm_head`` 保持非量化，以维持既有质量评测口径。
    """

    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        return_eagle_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, positions, return_eagle_features)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
