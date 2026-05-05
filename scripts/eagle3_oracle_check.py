"""独立数值 oracle：核对 myvllm.models.eagle3.Eagle3DraftModel 与手写前向
在真实下载的 EAGLE-3 checkpoint 权重上数值一致。

``manual_forward_chain``/``manual_*`` 系列函数**不 import 任何
myvllm.layers / myvllm.models 符号**，只用最原始的 torch 算子重新推导
RMSNorm / RoPE / attention / SwiGLU，满足 .claude/rules/kernels.md 的
oracle 独立性要求（oracle 不能与被测实现共享同一套推导）。

embed_tokens 用固定种子的随机矩阵代替真实 Qwen3-4B 词嵌入：这里要验证的是
"chain 递推的数学是否算对"，与词嵌入的具体数值无关，只要 oracle 与
``Eagle3DraftModel`` 用同一份嵌入矩阵，比较结果就能真实反映递推实现的
一致性，同时避免为了这一步骤加载完整 4B 目标模型的开销。

用法：
    uv run python scripts/eagle3_oracle_check.py \\
        --eagle3-model ~/huggingface/Qwen3-4B_eagle3 --k 5

这是一次性验证脚本（依赖真实下载的 checkpoint），不进 tests/、不在 CI 里跑；
产出的数值误差量级人工判读，记入 spec 或 results/。
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from myvllm.models.eagle3 import Eagle3DraftModel

torch.manual_seed(0)


def manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return x.to(orig_dtype) * weight


def manual_rope_cos_sin(position: int, head_dim: int, base: float, dtype, device):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    freqs = position * inv_freq
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def manual_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (..., head_dim)；cos/sin: (head_dim//2,)，与 myvllm 的 chunk-half 约定一致
    # （非交错 rotate-half，HF Llama/Qwen 系公共约定）。
    x1, x2 = x.float().chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


def manual_attention_step(x, tensors, num_heads, num_kv_heads, head_dim, position, rope_base, kv_cache):
    q = (x @ tensors["midlayer.self_attn.q_proj.weight"].T).view(1, num_heads, head_dim)
    k = (x @ tensors["midlayer.self_attn.k_proj.weight"].T).view(1, num_kv_heads, head_dim)
    v = (x @ tensors["midlayer.self_attn.v_proj.weight"].T).view(1, num_kv_heads, head_dim)
    cos, sin = manual_rope_cos_sin(position, head_dim, rope_base, x.dtype, x.device)
    q = manual_apply_rope(q, cos, sin)
    k = manual_apply_rope(k, cos, sin)
    if kv_cache is not None:
        k_prev, v_prev = kv_cache
        k = torch.cat([k_prev, k], dim=0)
        v = torch.cat([v_prev, v], dim=0)
    new_kv_cache = (k, v)
    rep = num_heads // num_kv_heads
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    scale = head_dim ** -0.5
    q_ = q.transpose(0, 1)              # (num_heads, 1, head_dim)
    k_ = k_rep.transpose(0, 1)          # (num_heads, kv_len, head_dim)
    v_ = v_rep.transpose(0, 1)
    scores = torch.matmul(q_, k_.transpose(-1, -2)) * scale
    probs = torch.softmax(scores.float(), dim=-1).to(v_.dtype)
    out = torch.matmul(probs, v_).transpose(0, 1).reshape(1, -1)
    out = out @ tensors["midlayer.self_attn.o_proj.weight"].T
    return out, new_kv_cache


def manual_forward_chain(tensors, embed_weight, fused_features, last_token_id, k, cfg, start_position=0):
    hidden = cfg["hidden_size"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    rope_base = cfg["rope_theta"]

    h = fused_features @ tensors["fc.weight"].T   # (1, hidden)，只算一次
    t = last_token_id.view(1)
    kv_cache = None
    drafts, logits_per_step = [], []
    for i in range(k):
        emb = embed_weight[t]                      # (1, hidden)
        residual = h
        a = manual_rmsnorm(h, tensors["midlayer.hidden_norm.weight"], eps)
        b = manual_rmsnorm(emb, tensors["midlayer.input_layernorm.weight"], eps)
        attn_in = torch.cat([b, a], dim=-1)         # (1, 2*hidden)
        attn_out, kv_cache = manual_attention_step(
            attn_in, tensors, num_heads, num_kv_heads, head_dim, start_position + i, rope_base, kv_cache
        )
        h = residual + attn_out
        residual2 = h
        normed = manual_rmsnorm(h, tensors["midlayer.post_attention_layernorm.weight"], eps)
        gate = normed @ tensors["midlayer.mlp.gate_proj.weight"].T
        up = normed @ tensors["midlayer.mlp.up_proj.weight"].T
        mlp_out = (F.silu(gate) * up) @ tensors["midlayer.mlp.down_proj.weight"].T
        h = residual2 + mlp_out
        normed_final = manual_rmsnorm(h, tensors["norm.weight"], eps)
        logits = normed_final @ tensors["lm_head.weight"].T   # (1, draft_vocab_size)
        logits_per_step.append(logits)
        draft_id = logits.argmax(dim=-1)
        true_id = draft_id + tensors["d2t"][draft_id]
        drafts.append(int(true_id.item()))
        t = true_id
    return drafts, logits_per_step


def model_forward_chain_with_logits(model: Eagle3DraftModel, fused_features, last_token_id, k, start_position=0):
    """复现 Eagle3DraftModel.forward_chain 的同一循环，额外收集每步 logits
    （forward_chain 本身只返回 token id）。调用的是被测模型自身的子模块，
    不是独立 oracle——用于跟 manual_forward_chain 的输出逐步对照。"""
    device = model.fc.weight.device
    h = model.fc(fused_features.to(device))
    t = last_token_id.view(1).to(device)
    kv_cache = None
    drafts, logits_per_step = [], []
    with torch.no_grad():
        for i in range(k):
            emb = model.embed_tokens(t)
            residual = h
            a = model.hidden_norm(h)
            b = model.input_layernorm(emb)
            attn_in = torch.cat([b, a], dim=-1)
            attn_out, kv_cache = model.self_attn(attn_in, position=start_position + i, kv_cache=kv_cache)
            h = residual + attn_out
            residual2 = h
            h = residual2 + model.mlp(model.post_attention_layernorm(h))
            logits = model.lm_head(model.norm(h))
            logits_per_step.append(logits)
            draft_id = logits.argmax(dim=-1)
            true_id = draft_id + model.d2t[draft_id]
            drafts.append(int(true_id.item()))
            t = true_id
    return drafts, logits_per_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eagle3-model", default=os.path.expanduser("~/huggingface/Qwen3-4B_eagle3"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--last-token-id", type=int, default=100)
    parser.add_argument("--start-position", type=int, default=137,
                         help="非零默认值：顺带核对 RoPE 位置是否正确从绝对位置延续，而非每次从 0 计数")
    args = parser.parse_args()

    with open(os.path.join(args.eagle3_model, "config.json"), encoding="utf-8") as handle:
        cfg = json.load(handle)
    tensors = load_file(os.path.join(args.eagle3_model, "model.safetensors"))
    dtype = tensors["fc.weight"].dtype  # 与 checkpoint 原生精度一致，通常是 bf16
    # 刻意不转 float32：myvllm.layers.layernorm.RMSNorm.rms_forward 里
    # `x = x.float()` 在输入已经是 float32 时是 no-op（同一底层存储，非拷贝），
    # 后续 `x.mul_(...)` 的原地写会直接污染调用方仍持有的输入张量引用——
    # 这在生产路径下无害，因为 hidden_states 恒为 bf16/fp16，`.float()`
    # 总会触发真实拷贝；只有在（像这里）强行把一切转成 float32 时才会现形。
    # 保持 checkpoint 原生 bf16 既避免这个陷阱，也更贴近真实部署精度。

    torch.manual_seed(0)
    embed_weight = torch.randn(cfg["vocab_size"], cfg["hidden_size"], dtype=dtype) * 0.02
    fused_features = torch.randn(1, cfg["hidden_size"] * 3, dtype=dtype)
    last_token_id = torch.tensor([args.last_token_id], dtype=torch.long)

    target_hf_config = SimpleNamespace(
        hidden_size=cfg["hidden_size"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
    )
    model = Eagle3DraftModel(
        SimpleNamespace(**{k: cfg[k] for k in (
            "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
            "draft_vocab_size", "vocab_size", "intermediate_size", "hidden_act",
            "rms_norm_eps", "rope_theta", "max_position_embeddings",
        )}),
        target_embed_tokens=torch.nn.Embedding.from_pretrained(embed_weight, freeze=True),
    ).to(dtype)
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
    assert not unexpected and all(m.startswith("embed_tokens.") for m in missing)

    manual_drafts, manual_logits = manual_forward_chain(
        tensors, embed_weight, fused_features, last_token_id, args.k, cfg,
        start_position=args.start_position,
    )
    model_drafts, model_logits = model_forward_chain_with_logits(
        model, fused_features, last_token_id, args.k, start_position=args.start_position
    )

    print(f"manual top-1 drafts: {manual_drafts}")
    print(f"model  top-1 drafts: {model_drafts}")
    print(f"top-1 token id match: {manual_drafts == model_drafts}")
    for i, (m_logits, mo_logits) in enumerate(zip(manual_logits, model_logits)):
        # 相对误差只在 top-5（按 manual 侧幅值）上算：其余接近 0 的类别分母
        # 极小，会把 bf16 舍入噪声放大成看似巨大的相对误差，掩盖真正有意义的
        # 数值——这些类别本就不影响 argmax，不该主导误差判读。
        top5 = m_logits.float().abs().topk(5, dim=-1).indices
        m_top5 = m_logits.float().gather(-1, top5)
        mo_top5 = mo_logits.float().gather(-1, top5)
        diff_top5 = (m_top5 - mo_top5).abs()
        rel_err_top5 = (diff_top5 / m_top5.abs().clamp_min(1e-6)).max().item()
        abs_err_all = (m_logits.float() - mo_logits.float()).abs().max().item()
        top5_set_match = set(m_logits.float().topk(5, dim=-1).indices[0].tolist()) == set(
            mo_logits.float().topk(5, dim=-1).indices[0].tolist()
        )
        print(
            f"step {i}: max_abs_error(all 32000 classes)={abs_err_all:.6g} "
            f"max_rel_error(top-5 by magnitude)={rel_err_top5:.6g} top5_set_match={top5_set_match}"
        )


if __name__ == "__main__":
    main()
