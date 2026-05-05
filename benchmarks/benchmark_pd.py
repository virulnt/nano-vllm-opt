import os
from myvllm.config import Config
from myvllm.engine.pd_engine import PDEngine, kv_bytes
from myvllm.sampling_params import SamplingParams
from transformers import AutoTokenizer


def three_stage(path, use_ipc):
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}],
               tokenize=False, add_generation_prompt=True)
               for p in ["The capital of France is", "Explain paged attention"]]
    pd = PDEngine(path, use_ipc=use_ipc, enforce_eager=True, max_num_batched_tokens=2048)
    pd.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64))
    label = "IPC" if use_ipc else "CPU-Queue"
    for rid, s in sorted(pd.last_stats.items()):
        print(f"[{label}] req{rid}: prefill={s['prefill_ms']:.1f}ms "
              f"transfer={s['transfer_ms']:.3f}ms decode={s['decode_ms']:.1f}ms")
    pd.close()


def size_table(path):
    hf = Config(path, gpu_memory_utilization=0.35).hf_config
    print("seq_len |  KV bytes (block 格式)")
    for sl in (64, 256, 1024, 4096):
        print(f"{sl:7d} | {kv_bytes(hf, sl, 256) / 1024 / 1024:.2f} MB")


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    three_stage(path, use_ipc=False)
    three_stage(path, use_ipc=True)
    size_table(path)


if __name__ == "__main__":
    main()
