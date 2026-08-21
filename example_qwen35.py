import argparse
import os

from transformers import AutoTokenizer

from myvllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="~/huggingface/Qwen3.5-4B")
    parser.add_argument("--fp8-kv", action="store_true")
    args = parser.parse_args()
    path = os.path.expanduser(args.model)
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(
        path,
        attention_backend="triton" if args.fp8_kv else "flash_attn",
        kvcache_dtype="fp8_per_token_head" if args.fp8_kv else "fp16",
        enforce_eager=True,
        enable_prefix_cache=False,
        kvcache_block_size=16 if args.fp8_kv else 256,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        gpu_memory_utilization=0.85,
        w8a8_producer_fusion=False if "W8A8" in path else True,
    )
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "用一句话介绍你自己。"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    ]
    try:
        outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=16))
        print(outputs[0]["text"])
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
