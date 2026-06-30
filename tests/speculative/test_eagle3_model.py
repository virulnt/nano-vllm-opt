import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from torch import nn

from myvllm.models.eagle3 import Eagle3DraftModel, load_eagle3_checkpoint


def _tiny_config(hidden=32, heads=4, kv_heads=2, head_dim=8, draft_vocab=50, vocab=200):
    return SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        draft_vocab_size=draft_vocab,
        vocab_size=vocab,
        intermediate_size=64,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=128,
    )


def test_embed_tokens_is_shared_reference_not_copy():
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    assert model.embed_tokens is target_embed


def test_forward_chain_produces_k_valid_token_ids():
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    fused = torch.randn(1, 32 * 3)
    drafts, _ = model.forward_chain(fused, last_token_id=5, k=4, start_position=10)
    assert len(drafts) == 4
    assert all(0 <= t < 200 for t in drafts)


def test_forward_chain_accepts_tensor_last_token_id():
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    fused = torch.randn(1, 32 * 3)
    drafts, _ = model.forward_chain(fused, last_token_id=torch.tensor([7]), k=2, start_position=3)
    assert len(drafts) == 2


def test_forward_chain_is_translation_invariant_with_no_prior_history():
    # RoPE 的核心性质：attention 分数只依赖 query/key 的相对位置差，不依赖
    # 绝对位置。这里 kv_cache 显式传 None（无历史），因此同一批相对位置在
    # 任意 start_position 下数学上必然给出完全相同的输出——这不是巧合，是
    # RoPE 的平移不变性。一旦传入非空 kv_cache（见 test_prime_* 系列），
    # 同一相对位置窗口会插入不同绝对位置的历史 key，不再平移不变。
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    fused = torch.randn(1, 32 * 3)
    drafts_at_0, _ = model.forward_chain(fused, last_token_id=7, k=3, start_position=0, kv_cache=None)
    drafts_at_100, _ = model.forward_chain(fused, last_token_id=7, k=3, start_position=100, kv_cache=None)
    assert drafts_at_0 == drafts_at_100


def test_prime_with_empty_history_is_noop():
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    kv_cache = model.prime(torch.empty(0, 32 * 3), [], start_position=5, kv_cache=None)
    assert kv_cache is None


def test_prime_then_forward_chain_matches_manual_two_step_recursion():
    # prime() 处理"真实历史位置 0"，随后 forward_chain 的 seed 步骤处理
    # "真实历史位置 1"——这必须与直接把两步都当成 forward_chain 内部递推
    # （反正 Eagle3Attention 只关心 kv_cache 里已有多少个位置，不区分是
    # prime 写入的还是 forward_chain 自己递推出来的）数值完全一致，因为
    # 两条路径共享同一个 _midlayer_step。这是 prime 的正确性 oracle：不依赖
    # 真实 checkpoint 权重，只验证"分两次真实位置调用"与"一次链式调用"
    # 在数学上等价。
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    fused0 = torch.randn(1, 32 * 3)
    fused1 = torch.randn(1, 32 * 3)
    token0, token1 = 11, 22

    primed_kv = model.prime(fused0, [token0], start_position=0, kv_cache=None)
    drafts_primed, seed_kv = model.forward_chain(
        fused1, last_token_id=token1, k=2, start_position=1, kv_cache=primed_kv
    )

    # 等价重述：用 forward_chain 自己的递推跑两步，第一步喂 fused0/token0
    # （seed），第二步的输入本应是 fused1，但 forward_chain 的 i>=1 只会用
    # 上一步自己的 h 而非外部 fused_features——所以改用两次独立 forward_chain
    # 调用、手动把第一次的 seed_kv_cache 接到第二次，直接复现 prime 应该做的事。
    _, kv_after_step0 = model.forward_chain(fused0, last_token_id=token0, k=1, start_position=0, kv_cache=None)
    drafts_manual, seed_kv_manual = model.forward_chain(
        fused1, last_token_id=token1, k=2, start_position=1, kv_cache=kv_after_step0
    )

    assert drafts_primed == drafts_manual
    for a, b in zip(seed_kv, seed_kv_manual):
        assert torch.allclose(a, b)


def test_prime_changes_forward_chain_output_vs_no_history():
    # 根因回归断言：如果 prime 写入的历史对 forward_chain 的输出没有任何
    # 影响，就说明持久 KV 没有真正生效，会静默退回到"每次从零构造"的旧
    # bug 行为。用不同的历史内容必须产出不同结果来证明历史确实进入了
    # attention 的 key/value。
    # 固定 seed：随机初始化的 tiny 模型在少数权重下 argmax 会塌到同一个 token，
    # 让本断言按运行成败随机（实测 8 个 seed 里 seed=3 塌陷）。这是断言口径问题，
    # 不是 prime 的行为问题——见 .claude/rules/tests.md「随机用例固定 seed」。
    torch.manual_seed(0)
    target_embed = nn.Embedding(200, 32)
    model = Eagle3DraftModel(_tiny_config(), target_embed)
    fused_seed = torch.randn(1, 32 * 3)

    drafts_no_history, _ = model.forward_chain(fused_seed, last_token_id=9, k=3, start_position=5, kv_cache=None)

    kv_from_history_a = model.prime(torch.randn(5, 32 * 3), [1, 2, 3, 4, 5], start_position=0, kv_cache=None)
    drafts_with_history_a, _ = model.forward_chain(
        fused_seed, last_token_id=9, k=3, start_position=5, kv_cache=kv_from_history_a
    )

    assert drafts_no_history != drafts_with_history_a


def _checkpoint_config_json(**overrides) -> dict:
    base = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "draft_vocab_size": 50,
        "vocab_size": 200,
        "intermediate_size": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
    }
    base.update(overrides)
    return base


def test_checkpoint_shape_mismatch_rejected_before_reading_weights(tmp_path):
    # 故意不写 model.safetensors：断言必须在读权重之前就失败，不依赖权重文件存在。
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config_json(hidden_size=999)))
    target_hf_config = SimpleNamespace(
        hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8
    )
    target_embed = nn.Embedding(200, 32)
    with pytest.raises(AssertionError, match="hidden_size"):
        load_eagle3_checkpoint(str(tmp_path), target_hf_config, target_embed)
