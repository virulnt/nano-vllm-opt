import os

from transformers import AutoTokenizer

from myvllm.engine.pd_engine import PDEngine
from myvllm.sampling_params import SamplingParams


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in ["introduce yourself", "list primes under 30"]
    ]
    pd = PDEngine(path, use_ipc=True, enforce_eager=True)
    out = pd.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64))
    for o in out:
        print(o["text"])
        print("---")
    print("stats:", pd.last_stats)
    pd.close()


if __name__ == "__main__":
    main()
