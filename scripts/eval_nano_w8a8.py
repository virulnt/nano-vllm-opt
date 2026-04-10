"""评测 compressed-tensors 产物的 W8A8 corpus PPL。

与 `eval_w8a8_community.py` 的区别：那份解的是 GPTQModel 的 int32 打包布局，
这份走 `myvllm.quant.importer`，即交付路径上的那一层 adapter。评测和交付共用同一个
导入实现，才能保证「评测时对的」等于「加载时对的」。

口径与 Task 1/3 一致：nano-vllm 的 FP 模型 + 我们自研的逐 token A8 fake quant，
权重换成产物反量化的结果；评测集 wikitext-2 test/validation 各 32×512。

注意这里只是**数值 oracle**——真实推理走 INT8×INT8 GEMM，不会把权重反量化回 FP。
它的作用是在 Task 4 的 loader 就位前，把「产物对不对」与「loader 对不对」分开。
"""

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch

from benchmarks.activation_quant_analysis import (
    _GPU_MEMORY_UTILIZATION,
    _MAX_MODEL_LEN,
    _MAX_NUM_BATCHED_TOKENS,
    collect_quant_linears,
    fake_quant_activation_per_token,
    fingerprint_chunks,
    load_corpus_chunks,
    sequence_nll,
)
from myvllm.quant.importer import import_runtime_weights

# nano-vllm 的合并模块 -> HF 成员，顺序即沿输出维的拼接顺序
MERGED_MEMBERS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "o": ("self_attn.o_proj",),
    "down": ("mlp.down_proj",),
}
NORMS = ("input_layernorm", "post_attention_layernorm")


def dequantize(weight: torch.Tensor, scale: torch.Tensor,
               dtype: torch.dtype) -> torch.Tensor:
    """`int8 [N,K] × fp32 [N]` -> FP 权重 [N,K]。对称量化，无零点。"""
    return (weight.to(torch.float32) * scale.view(-1, 1)).to(dtype)


@torch.inference_mode()
def evaluate(artifact: Path, model_path: str, split: str, case: str,
             quantize_activations: bool = True) -> dict:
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
        gpu_memory_utilization=_GPU_MEMORY_UTILIZATION,
        max_model_len=_MAX_MODEL_LEN,
        max_num_batched_tokens=_MAX_NUM_BATCHED_TOKENS,
    )
    model = llm.model_runner.model
    modules = dict(model.named_modules())
    tensors = import_runtime_weights(artifact)

    replaced = 0
    for layer_id, projection, module in collect_quant_linears(model):
        prefix = f"model.layers.{layer_id}."
        parts = []
        for member in MERGED_MEMBERS[projection]:
            weight = tensors[f"{prefix}{member}.weight"]
            scale = tensors[f"{prefix}{member}.weight_scale"]
            parts.append(dequantize(weight, scale, module.weight.dtype))
        module.weight.data.copy_(torch.cat(parts, dim=0).to(module.weight.device))
        replaced += 1

    # norm 必须取产物里的值：平滑把 gamma/s 折进去了，用原始 norm 会破坏等价性
    for layer_id in sorted({lid for lid, _p, _m in collect_quant_linears(model)}):
        for norm_name in NORMS:
            key = f"model.layers.{layer_id}.{norm_name}.weight"
            if key in tensors:
                norm = modules[f"model.layers.{layer_id}.{norm_name}"]
                norm.weight.data.copy_(tensors[key].to(norm.weight.device))

    if quantize_activations:
        for _lid, _proj, module in collect_quant_linears(model):
            module.register_forward_pre_hook(
                lambda _m, args: (fake_quant_activation_per_token(args[0]),)
                + tuple(args[1:])
            )

    total_nll, total_tokens = 0.0, 0
    for ids in chunks:
        total_nll += sequence_nll(llm.forward_logits(ids), ids)
        total_tokens += len(ids) - 1

    return {
        "case": case,
        "split": split,
        "corpus_ppl": math.exp(total_nll / total_tokens),
        "activation_quant": quantize_activations,
        "replaced_modules": replaced,
        "num_tokens": total_tokens,
        "dataset_fingerprint": fingerprint_chunks(chunks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default=str(Path("~/huggingface/Qwen3-4B").expanduser()))
    parser.add_argument("--no-act-quant", action="store_true",
                        help="只换权重、不量化激活（用于隔离权重侧误差）")
    args = parser.parse_args()

    result = evaluate(
        args.artifact, args.model, args.split, args.case,
        quantize_activations=not args.no_act_quant,
    )
    print("RESULT_JSON " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
