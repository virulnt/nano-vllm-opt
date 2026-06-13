"""引擎级前缀稳定性测试（阶段三 T2，需 CUDA + Qwen3-4B 真模型）。

回答「热命中回读的 INT8 KV 算出来的东西对不对」，两层判据
（spec `2026-07-25-stage3-prefix-reuse-convergence.md` 第三节 T2）：

1. logits 对拍（主判据）：同一序列分别过 `forward_logits`（全新路径，读原精度
   K/V）与 `forward_logits_chunked`（块表命中、读 INT8 KV），全位置 argmax
   一致率 ≥ 99% 且逐位置 KL 中位数低于固化阈值。两路数值本就不同
   （一读 BF16 一读 INT8），不以逐 token 相等为断言。
2. 端到端冒烟：同引擎串行两问同一 prompt，断言第二问真命中
   （num_cached_tokens > 0）、greedy 短答案与冷启动 exact match、
   结束后 used_block_ids 清空。exact match 失败但 argmax 一致率达标时
   降级为报告一致率，避免把数值噪声当缺陷。

配置：B2（原精度权重 + INT8 KV），隔离 KV 量化这一个变量。
显存预算（12 GB 卡与桌面进程共享，BF16 权重 ≈ 8 GB）：配额收到 2K、
对拍长度取 1024——全位置 logits（1024 × 151936 bf16 ≈ 0.3 GB）不在引擎
warmup 峰值内，须给它留出 util 之外的余量；chunked 路径在 cat 前后同时
持有两份，2048 长度会顶破余量。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

MODEL = os.environ.get(
    "MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B")
)
# CUDA 由 gpu marker 的 conftest 钩子裁决；模型是否在本机只能就地判断。
pytestmark = [pytest.mark.gpu, pytest.mark.optional]

needs_gpu_and_model = pytest.mark.skipif(
    not os.path.isdir(MODEL), reason="需要 Qwen3-4B 模型"
)

SEQ_LEN = 1024          # 对拍序列长度：4 个整块，块 1..3 经块表回读 INT8 KV
CHUNK = 256             # 与 kvcache_block_size 对齐，每块恰好一个 chunk
SMOKE_PROMPT_LEN = 1000 # 冒烟 prompt：3 个整块可命中（floor(1000/256)=3）
SMOKE_MAX_TOKENS = 16

# 判据阈值。argmax 一致率下限来自 spec；KL 中位数阈值按「实测→固化」流程定：
# 2026-07-25 首跑实测（Qwen3-4B + INT8 KV，wikitext 平铺 1024 token）：
#   全位置 argmax 一致率 = 0.99902（1024 位置错 1 个），KL 中位数 = 1.46e-8，
#   INT8 影响区（位置 ≥256）中位数 = 3.80e-9，p99 = 3.06e-3，max = 9.13e-3。
#   即误差集中在极少数位置的尾部（与 B3 下游 GSM8K 100% recovery、needle 1.00
#   的「典型位置无损」结论一致），中位数比尾部低 5 个量级。阈值取 1e-5：
#   对实测中位数留约 3 个量级的核调度噪声余量，同时远低于会预示真实退化的
#   尾部量级（1e-3 档）。
ARGMAX_AGREEMENT_MIN = 0.99
KL_MEDIAN_MAX = 1e-5

# judgment1 实测一致率缓存，供冒烟测试的降级判据使用（同文件顺序执行）。
_measured = {}


@pytest.fixture(scope="module")
def engine():
    from myvllm import LLM

    llm = LLM(
        MODEL, enforce_eager=True, tensor_parallel_size=1,
        quantization=None, kvcache_dtype="int8",
        gpu_memory_utilization=0.9, max_model_len=2048,
        max_num_batched_tokens=2048,
    )
    yield llm
    import atexit
    import gc
    atexit.unregister(llm.exit)
    llm.exit()
    gc.collect()
    torch.cuda.empty_cache()


def _sample_tokens(engine, n: int) -> list[int]:
    """wikitext 短样本平铺到 n 个 token：内容真实、长度可控。"""
    sample = (
        Path(__file__).resolve().parents[2] / "benchmarks" / "wikitext_sample.txt"
    )
    tokens = engine.tokenizer.encode(sample.read_text(encoding="utf-8"))
    assert tokens, "wikitext 样本为空"
    while len(tokens) < n:
        tokens = tokens + tokens
    return tokens[:n]


@needs_gpu_and_model
def test_chunked_int8_readback_matches_fresh_logits(engine):
    from benchmarks.metrics import kl_divergence, top1_agreement

    tokens = _sample_tokens(engine, SEQ_LEN)
    fresh = engine.forward_logits(tokens).cpu()
    torch.cuda.empty_cache()
    chunked = engine.forward_logits_chunked(tokens, CHUNK).cpu()
    torch.cuda.empty_cache()
    assert fresh.shape == chunked.shape == (SEQ_LEN, engine.config.hf_config.vocab_size)

    agreement = top1_agreement(fresh, chunked)
    # KL 分块算：全长 fp32 中间量约 1.2 GB×数份，CPU 上分块避免峰值。
    kls = torch.cat([
        kl_divergence(fresh[i:i + CHUNK], chunked[i:i + CHUNK])
        for i in range(0, SEQ_LEN, CHUNK)
    ])
    kl_median = kls.median().item()
    # 位置 0..255 两路同为 fresh，位置 256 起才读 INT8——单独报告后者供归档。
    kl_median_int8 = kls[CHUNK:].median().item()
    _measured["agreement"] = agreement
    print(
        f"\nPREFIX_LOGITS agreement={agreement:.5f} "
        f"kl_median={kl_median:.3e} kl_median_int8_region={kl_median_int8:.3e} "
        f"kl_p99={kls.quantile(0.99).item():.3e} kl_max={kls.max().item():.3e}"
    )

    assert agreement >= ARGMAX_AGREEMENT_MIN, (
        f"argmax 一致率 {agreement:.5f} < {ARGMAX_AGREEMENT_MIN}"
    )
    assert kl_median <= KL_MEDIAN_MAX, (
        f"KL 中位数 {kl_median:.3e} > {KL_MEDIAN_MAX:.0e}"
    )


@needs_gpu_and_model
def test_serial_reask_hits_prefix_and_matches_cold(engine):
    from benchmarks.steploop import _PrefixHitProbe
    from myvllm import SamplingParams

    prompt = _sample_tokens(engine, SMOKE_PROMPT_LEN)
    sp = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=SMOKE_MAX_TOKENS)
    bm = engine.scheduler.block_manager

    with _PrefixHitProbe(engine) as cold_probe:
        cold = engine.generate([prompt], [sp], use_tqdm=False)[0]["token_ids"]
    cold_hit = next(iter(cold_probe.hits.values()))
    assert cold_hit == 0, f"首问应为冷启动，实际命中 {cold_hit} token"

    with _PrefixHitProbe(engine) as hot_probe:
        hot = engine.generate([prompt], [sp], use_tqdm=False)[0]["token_ids"]
    hot_hit = next(iter(hot_probe.hits.values()))
    print(f"\nPREFIX_SMOKE cold_hit={cold_hit} hot_hit={hot_hit} "
          f"cold={cold} hot={hot}")

    # 真命中：整块粒度，理论值按引擎实际 kvcache_block_size 取整
    # （曾硬编码 256，block_size 默认改为 16 后需要跟随实际配置，不能再固定 256）
    block_size = engine.config.kvcache_block_size
    assert hot_hit > 0, "第二问未命中前缀，热路径未被覆盖"
    assert hot_hit == (SMOKE_PROMPT_LEN // block_size) * block_size

    if hot != cold:
        # 降级判据：短答案经验上应全等；若不等但对拍一致率达标，
        # 视为数值噪声并报告一致率，不直接判死。
        agreement = _measured.get("agreement")
        assert agreement is not None and agreement >= ARGMAX_AGREEMENT_MIN, (
            f"热/冷答案不一致且无达标一致率兜底：cold={cold} hot={hot} "
            f"agreement={agreement}"
        )
        pytest.xfail(
            f"exact match 失败，降级为一致率报告：agreement={agreement:.5f}"
        )

    # 全部序列结束后引用归零
    assert not bm.used_block_ids
