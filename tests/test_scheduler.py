import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams


def make_scheduler(max_num_seqs=8, max_num_batched_tokens=1024, num_blocks=64, block_size=256):
    Sequence.block_size = block_size
    cfg = SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos=-1,                       # -1：永不误命中 eos
        kvcache_block_size=block_size,
        num_kvcache_blocks=num_blocks,
    )
    return Scheduler(cfg)


def make_seq(num_tokens, max_tokens=1000):
    sp = SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True)
    return Sequence(list(range(num_tokens)), sp)


def fake_step(sched):
    """schedule + 用假 token 走 postprocess，返回 (seqs, is_prefill)。"""
    seqs, is_prefill = sched.schedule()
    sched.postprocess(list(seqs), [1] * len(seqs), is_prefill)
    return seqs, is_prefill


def get_decode_seq(sched):
    """跑一条序列到 decode 阶段（已完成 prefill，正在生成），返回该 seq。"""
    seq = make_seq(10)
    sched.add(seq)
    seqs, is_prefill = fake_step(sched)          # prefill 该 seq
    assert is_prefill and seq in seqs
    return seq


def test_mixed_batch_contains_decode_and_prefill():
    sched = make_scheduler()
    decode_seq = get_decode_seq(sched)           # 已在 running
    new_seq = make_seq(20)
    sched.add(new_seq)                            # 新 prompt 进 waiting

    seqs, is_prefill = sched.schedule()

    assert is_prefill is True                     # 含 prefill → varlen 路径
    assert decode_seq in seqs, "正在 decode 的序列必须与 prefill 同批（mixed）"
    assert new_seq in seqs
    assert decode_seq.num_scheduled_tokens == 1   # decode 只推进 1 token
    assert decode_seq.is_prefill is False
    assert new_seq.num_scheduled_tokens == new_seq.num_tokens  # 新 seq 整段 prefill


def test_pure_decode_batch_flag():
    sched = make_scheduler()
    get_decode_seq(sched)
    seqs, is_prefill = sched.schedule()           # 无 waiting → 纯 decode
    assert is_prefill is False
    assert all(s.num_scheduled_tokens == 1 for s in seqs)


def test_decode_not_starved_by_pending_prefills():
    # budget 收紧到一次放不下所有 prefill，制造 waiting 持续积压
    sched = make_scheduler(max_num_seqs=8, max_num_batched_tokens=64, num_blocks=64, block_size=256)
    decode_seq = get_decode_seq(sched)
    # 塞入多条新 prompt，每条 40 token（>budget 一半，需分多步 prefill）
    for _ in range(5):
        sched.add(make_seq(40))

    start = decode_seq.num_completion_tokens
    for _ in range(3):
        seqs, _ = fake_step(sched)
        assert decode_seq in seqs, "waiting 积压时 decode 序列不应被饿死"
        assert decode_seq.num_scheduled_tokens in (0, 1)  # postprocess 后已清零

    # 3 步各 +1，decode 序列稳定推进
    assert decode_seq.num_completion_tokens == start + 3
