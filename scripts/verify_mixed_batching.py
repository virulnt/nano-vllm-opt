import os
from myvllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    # enforce_eager=False 保留纯 decode 的 cudagraph 快路径；mixed 步自动 eager
    llm = LLM(path, enforce_eager=False, tensor_parallel_size=1,
              max_num_seqs=8, max_num_batched_tokens=512)

    sp = SamplingParams(temperature=0.6, max_tokens=128)
    raw = ["introduce yourself",
           "list all prime numbers within 100",
           "explain what a transformer is in two sentences",
           "write a haiku about GPUs"]
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in raw]

    outputs = llm.generate(prompts, sp)
    for p, o in zip(raw, outputs):
        print(f"\nPrompt: {p!r}\nCompletion: {o['text']!r}")


if __name__ == "__main__":
    main()
