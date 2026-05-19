"""量化线通用 eval harness：PPL + 延迟/吞吐 + 输出对齐 oracle。

- compute_ppl:  teacher-forced 困惑度（复用 LLMEngine.forward_logits）
- bench_latency: 端到端生成的 tok/s 与延迟
- output_equal: 贪心解码逐 token 对齐 oracle（量化前后一致性用）

后续所有 Stage 复用本文件；口径：W4A16/decode-batch=1、W8A8/大 batch·prefill。
运行冒烟：python -m benchmarks.eval_harness  (需 CUDA + 一个本地模型)
"""
import time
import math
import torch


def output_equal(text_a: str, text_b: str) -> bool:
    """贪心解码下量化前后输出应逐字一致。"""
    return text_a == text_b


@torch.inference_mode()
def compute_ppl(llm, tokenizer, text: str, max_len: int = 2048) -> float:
    """在固定文本上算困惑度。row t 的 logits 预测 token t+1。"""
    ids = tokenizer(text, return_tensors="pt").input_ids[0, :max_len].tolist()
    if len(ids) < 2:
        return float("nan")
    logits = llm.forward_logits(ids)                      # (len, vocab), cuda
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(ids[1:], device=logprobs.device)
    nll = -logprobs[:-1].gather(1, tgt[:, None]).squeeze(1)
    return float(torch.exp(nll.mean()))


def bench_latency(llm, tokenizer, prompt: str, max_tokens: int, runs: int = 3) -> dict:
    """取多次运行里最快的一次，返回 tok/s 与总延迟(ms)。"""
    from myvllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    best = None
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate([prompt], sp)[0]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000
        ntok = len(tokenizer(out["text"]).input_ids)
        d = {"tok_s": ntok / (dt_ms / 1000) if dt_ms > 0 else float("nan"),
             "total_ms": dt_ms, "gen_tokens": ntok}
        if best is None or d["tok_s"] > best["tok_s"]:
            best = d
    return best


if __name__ == "__main__":
    # nano-vllm 用全局 process group / 固定 shm 名，一个进程只能建一个 LLM。
    # 故 harness 每次只跑一个配置：EVAL_QUANT=fp16|int8|w4a16，逐进程调用。
    import os
    from myvllm import LLM
    from transformers import AutoTokenizer

    path = os.path.expanduser(os.environ.get("EVAL_MODEL", "~/huggingface/Qwen3-0.6B"))
    q_env = os.environ.get("EVAL_QUANT", "fp16")
    quantization = None if q_env == "fp16" else q_env
    sample = os.path.join(os.path.dirname(__file__), "wikitext_sample.txt")
    text = open(sample, encoding="utf-8").read()
    tok = AutoTokenizer.from_pretrained(path)

    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1, quantization=quantization)
    ppl = compute_ppl(llm, tok, text)
    print(f"[{q_env:>6}] PPL={ppl:.4f}")
