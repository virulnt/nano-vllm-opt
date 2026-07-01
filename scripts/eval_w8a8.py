"""验证 llm-compressor W8A8 产物并评测 corpus PPL。"""

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch

from benchmarks.quality_utils import (
    QUALITY_GPU_MEMORY_UTILIZATION,
    QUALITY_MAX_MODEL_LEN,
    QUALITY_MAX_NUM_BATCHED_TOKENS,
    collect_quant_linears,
    fake_quant_activation_per_token,
    fingerprint_chunks,
    load_corpus_chunks,
    sequence_nll,
)
from myvllm.quant.compressed_tensors import unpack_weight_packed

MERGED_MEMBERS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "o": ("self_attn.o_proj",),
    "down": ("mlp.down_proj",),
}
NORMS = ("input_layernorm", "post_attention_layernorm")


def load_compressed_tensors(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text("utf-8"))
        files = sorted(set(index["weight_map"].values()))
    else:
        files = [item.name for item in sorted(path.glob("*.safetensors"))]
    tensors: dict[str, torch.Tensor] = {}
    for filename in files:
        tensors.update(load_file(path / filename))
    return tensors


def dequantize_w8(tensors: dict[str, torch.Tensor], base: str, dtype: torch.dtype):
    shape = tuple(int(v) for v in tensors[f"{base}.weight_shape"].tolist())
    q = unpack_weight_packed(tensors[f"{base}.weight_packed"], shape, 8)
    scale = tensors[f"{base}.weight_scale"].reshape(shape[0], -1)
    if scale.shape[1] != 1:
        raise ValueError(f"{base} 不是 W8 per-channel scale：{tuple(scale.shape)}")
    return (q.float() * scale.float()).to(dtype)


def verify_unpack(compressed_dir: Path, folded_dir: Path, samples: int = 4) -> None:
    from safetensors import safe_open

    tensors = load_compressed_tensors(compressed_dir)
    with safe_open(folded_dir / "model.safetensors", framework="pt") as handle:
        checked = 0
        for layer in range(samples):
            for member in ("self_attn.q_proj", "mlp.down_proj"):
                base = f"model.layers.{layer}.{member}"
                reference = handle.get_tensor(f"{base}.weight").float()
                restored = dequantize_w8(tensors, base, torch.float32)
                rel = float((restored - reference).norm() / reference.norm())
                print(f"  {base:44s} 相对误差 {rel:.5f}")
                if rel >= 0.03:
                    raise AssertionError(f"{base} W8 解包偏差过大")
                checked += 1
    print(f"[verify] {checked} 个 compressed-tensors 模块通过校验")


@torch.inference_mode()
def evaluate(compressed_dir: Path, model_path: str, split: str, case: str) -> dict:
    from transformers import AutoTokenizer
    from myvllm import LLM

    torch.manual_seed(1234)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    chunks = load_corpus_chunks(tokenizer, 32, 512, split=split)
    llm = LLM(
        model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        quantization=None,
        gpu_memory_utilization=QUALITY_GPU_MEMORY_UTILIZATION,
        max_model_len=QUALITY_MAX_MODEL_LEN,
        max_num_batched_tokens=QUALITY_MAX_NUM_BATCHED_TOKENS,
    )
    model = llm.model_runner.model
    modules = dict(model.named_modules())
    tensors = load_compressed_tensors(compressed_dir)

    replaced = 0
    for layer_id, projection, module in collect_quant_linears(model):
        prefix = f"model.layers.{layer_id}."
        parts = [
            dequantize_w8(tensors, f"{prefix}{member}", module.weight.dtype)
            for member in MERGED_MEMBERS[projection]
        ]
        module.weight.data.copy_(torch.cat(parts, dim=0).to(module.weight.device))
        replaced += 1
    for layer_id in sorted({lid for lid, _p, _m in collect_quant_linears(model)}):
        for norm_name in NORMS:
            key = f"model.layers.{layer_id}.{norm_name}.weight"
            norm = modules[f"model.layers.{layer_id}.{norm_name}"]
            norm.weight.data.copy_(tensors[key].to(norm.weight.device))
    for _lid, _proj, module in collect_quant_linears(model):
        module.register_forward_pre_hook(
            lambda _m, args: (fake_quant_activation_per_token(args[0]),) + tuple(args[1:])
        )

    total_nll = 0.0
    total_tokens = 0
    for ids in chunks:
        total_nll += sequence_nll(llm.forward_logits(ids), ids)
        total_tokens += len(ids) - 1
    return {
        "case": case,
        "split": split,
        "corpus_ppl": math.exp(total_nll / total_tokens),
        "replaced_modules": replaced,
        "num_tokens": total_tokens,
        "dataset_fingerprint": fingerprint_chunks(chunks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compressed-dir",
        type=Path,
        default=Path("~/huggingface/w8a8-community/gptq-a0.8").expanduser(),
    )
    parser.add_argument(
        "--folded-dir",
        type=Path,
        default=Path("~/huggingface/w8a8-community/folded-a0.8").expanduser(),
    )
    parser.add_argument("--model", default=str(Path("~/huggingface/Qwen3-4B").expanduser()))
    parser.add_argument("--split", default="test")
    parser.add_argument("--case", default="llmc_smooth_gptq_w8a8_a0.8")
    parser.add_argument("--stages", default="verify,eval")
    args = parser.parse_args()
    stages = {stage.strip() for stage in args.stages.split(",") if stage.strip()}
    if "verify" in stages:
        verify_unpack(args.compressed_dir, args.folded_dir)
    if "eval" in stages:
        result = evaluate(args.compressed_dir, args.model, args.split, args.case)
        print("RESULT_JSON " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
