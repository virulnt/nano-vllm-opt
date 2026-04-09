"""解包 GPTQ 8bit 产物并测 corpus PPL，回答「换成 GPTQ 后社区 alpha 是否成立」。

GPTQ 产物的布局（已由 gptqmodel 源码与实际张量确认）：

    qweight  [K/4, N] int32   沿输入维每 4 个 8bit 值打进一个 int32，LSB 优先
    qzeros   [G, N/4] int32   同样的打包方式，但沿输出维
    scales   [G, N]   fp16    group_size=-1 时 G=1，即 per-output-channel

反量化：`W[n, k] = (q[k, n] - zero[n]) * scale[n]`。

评测口径与 Task 1/3 完全一致：nano-vllm 的 FP 模型 + 逐 token A8 fake quant，
权重换成 GPTQ 反量化的结果。评测集是 wikitext-2 test/validation 的 32×512。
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

PACK_BITS = 8
PACK_FACTOR = 32 // PACK_BITS  # 4

# nano-vllm 的合并模块 -> HF 成员，顺序即拼接顺序
MERGED_MEMBERS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "o": ("self_attn.o_proj",),
    "down": ("mlp.down_proj",),
}
NORMS = ("input_layernorm", "post_attention_layernorm")


def unpack_int32(packed: torch.Tensor, axis_len: int) -> torch.Tensor:
    """把 [n/4, m] 的 int32 沿第 0 维解包成 [n, m] 的 0..255 整数。"""
    shifts = torch.arange(0, 32, PACK_BITS, device=packed.device, dtype=torch.int32)
    out = (packed.unsqueeze(1) >> shifts.view(1, -1, 1)) & 0xFF
    return out.reshape(-1, packed.shape[1])[:axis_len]


def unpack_int32_dim1(packed: torch.Tensor, axis_len: int) -> torch.Tensor:
    """把 [g, m/4] 的 int32 沿第 1 维解包成 [g, m]。

    qzeros 与 qweight 的打包方向不同：qweight 沿输入维、qzeros 沿输出维，
    两者不能共用一个解包函数。
    """
    shifts = torch.arange(0, 32, PACK_BITS, device=packed.device, dtype=torch.int32)
    out = (packed.unsqueeze(-1) >> shifts.view(1, 1, -1)) & 0xFF
    return out.reshape(packed.shape[0], -1)[:, :axis_len]


def dequantize_gptq(qweight: torch.Tensor, qzeros: torch.Tensor,
                    scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """GPTQ 张量 -> FP 权重 [N, K]（与 nn.Linear.weight 同朝向）。"""
    in_features = qweight.shape[0] * PACK_FACTOR
    out_features = scales.shape[1]
    q = unpack_int32(qweight.to(torch.int32), in_features).to(torch.float32)  # [K, N]
    zeros = unpack_int32_dim1(qzeros.to(torch.int32), out_features).to(torch.float32)  # [G, N]

    # checkpoint 里存的是 `zero - 1`（GPTQ 的经典约定），必须加回来。
    #
    # 这一步不能省，也不能拿 GPTQModel 的 `TorchLinear.dequantize_weight()` 当基准：
    # 那个辅助函数直接用存盘值、没有 +1，实测重构误差 0.063，而加回 1 之后是 0.020
    # ——后者才与纯 RTN 8bit 的 0.017 同量级。判据是 q 的分布：实测均值 128.004、
    # 中位数 128.0，而 `quantization/quantizer.py:113` 对 sym 的定义就是
    # `zero = (maxq + 1) / 2 = 128`。所以网格中心是 128，存盘的 127 是减 1 后的值。
    zeros = zeros + 1.0
    expected_zero = (1 << (PACK_BITS - 1))
    unique = torch.unique(zeros)
    if unique.numel() != 1 or int(unique[0]) != expected_zero:
        raise ValueError(
            f"对称量化的零点应恒为 {expected_zero}，实际是 {unique.tolist()[:4]}；"
            "产物可能不是 sym=True，或 GPTQ 的零点约定已变"
        )

    # group_size=-1：只有一组，zero/scale 逐输出通道广播到所有输入行
    weight = (q - zeros[0].view(1, -1)) * scales[0].to(torch.float32).view(1, -1)
    return weight.T.contiguous().to(dtype)  # [N, K]


def load_gptq_tensors(gptq_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    index = json.loads((gptq_dir / "model.safetensors.index.json").read_text("utf-8"))
    tensors: dict[str, torch.Tensor] = {}
    for filename in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(gptq_dir / filename))
    return tensors


def verify_unpack(gptq_dir: Path, folded_dir: Path, samples: int = 4) -> None:
    """抽查若干模块：GPTQ 反量化结果必须接近折叠后的 FP 权重。

    这一步是解包逻辑的正确性门。位移方向、零点、转置任何一处写反，相对误差都会
    从 1e-2 量级跳到 1 附近，不可能蒙混过关。
    """
    from safetensors import safe_open

    tensors = load_gptq_tensors(gptq_dir)
    with safe_open(folded_dir / "model.safetensors", framework="pt") as handle:
        checked = 0
        for layer in range(samples):
            for member in ("self_attn.q_proj", "mlp.down_proj"):
                base = f"model.layers.{layer}.{member}"
                reference = handle.get_tensor(f"{base}.weight").to(torch.float32)
                restored = dequantize_gptq(
                    tensors[f"{base}.qweight"],
                    tensors[f"{base}.qzeros"],
                    tensors[f"{base}.scales"],
                    torch.float32,
                )
                assert restored.shape == reference.shape, (
                    f"{base}: shape {restored.shape} != {reference.shape}"
                )
                rel = float((restored - reference).norm() / reference.norm())
                print(f"  {base:44s} 相对误差 {rel:.5f}")
                assert rel < 0.03, f"{base} 反量化偏差过大，解包逻辑可疑"
                checked += 1
    print(f"[verify] {checked} 个模块通过解包校验")


@torch.inference_mode()
def evaluate(gptq_dir: Path, model_path: str, split: str, case: str) -> dict:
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
    tensors = load_gptq_tensors(gptq_dir)

    replaced = 0
    for layer_id, projection, module in collect_quant_linears(model):
        prefix = f"model.layers.{layer_id}."
        parts = [
            dequantize_gptq(
                tensors[f"{prefix}{member}.qweight"],
                tensors[f"{prefix}{member}.qzeros"],
                tensors[f"{prefix}{member}.scales"],
                module.weight.dtype,
            )
            for member in MERGED_MEMBERS[projection]
        ]
        module.weight.data.copy_(torch.cat(parts, dim=0).to(module.weight.device))
        replaced += 1
    # norm 必须换成折叠后的值，否则等价性被破坏
    for layer_id in sorted({lid for lid, _p, _m in collect_quant_linears(model)}):
        for norm_name in NORMS:
            key = f"model.layers.{layer_id}.{norm_name}.weight"
            norm = modules[f"model.layers.{layer_id}.{norm_name}"]
            norm.weight.data.copy_(tensors[key].to(norm.weight.device))

    for _lid, _proj, module in collect_quant_linears(model):
        module.register_forward_pre_hook(
            lambda _m, args: (fake_quant_activation_per_token(args[0]),) + tuple(args[1:])
        )

    total_nll, total_tokens = 0.0, 0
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
    parser.add_argument("--gptq-dir", type=Path,
                        default=Path("~/huggingface/w8a8-community/gptq-a0.8").expanduser())
    parser.add_argument("--folded-dir", type=Path,
                        default=Path("~/huggingface/w8a8-community/folded-a0.8").expanduser())
    parser.add_argument("--model", type=str,
                        default=str(Path("~/huggingface/Qwen3-4B").expanduser()))
    parser.add_argument("--split", default="test")
    parser.add_argument("--case", default="gptq_smooth_w8a8_a0.8")
    parser.add_argument("--stages", default="verify,eval")
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "verify" in stages:
        verify_unpack(args.gptq_dir, args.folded_dir)
    if "eval" in stages:
        result = evaluate(args.gptq_dir, args.model, args.split, args.case)
        print("RESULT_JSON " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
