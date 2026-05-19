"""对拍本仓库 EAGLE-3 draft 与指定 AngelSlim 源码版本的单链 token。

AngelSlim 的包级导入会拉起与本对拍无关的 benchmark 可选依赖，因此本脚本只加载
v0.2.0 所需的三个 draft 源文件。它不是安装器：调用方须先把固定 revision clone
到 ``--angelslim-source``，并在输出 manifest 中保留该 revision。
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from benchmarks.protocol import fingerprint_dataset, write_result_document
from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.utils.context import get_context, reset_context


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 AngelSlim 源文件：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_angelslim_drafter(source_root: Path):
    """绕开 AngelSlim 包级可选依赖，加载 v0.2 draft 类与配置类。"""
    eagle_root = (
        source_root / "angelslim/compressor/speculative/inference/models/eagle3"
    )
    draft_root = eagle_root / "draft"
    required = [
        eagle_root / "configuration_eagle3_model.py",
        draft_root / "base_model.py",
        draft_root / "llama3_eagle3.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"AngelSlim 源码不含 v0.2 EAGLE-3 draft 文件：{missing}"
        )

    package_paths = {
        "angelslim": source_root / "angelslim",
        "angelslim.compressor": source_root / "angelslim/compressor",
        "angelslim.compressor.speculative": source_root
        / "angelslim/compressor/speculative",
        "angelslim.compressor.speculative.inference": source_root
        / "angelslim/compressor/speculative/inference",
        "angelslim.compressor.speculative.inference.models": source_root
        / "angelslim/compressor/speculative/inference/models",
        "angelslim.compressor.speculative.inference.models.eagle3": eagle_root,
        "angelslim.compressor.speculative.inference.models.eagle3.draft": draft_root,
    }
    for name, path in package_paths.items():
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    prefix = "angelslim.compressor.speculative.inference.models.eagle3"
    config_module = _load_module(f"{prefix}.configuration_eagle3_model", required[0])
    _load_module(f"{prefix}.draft.base_model", required[1])
    draft_module = _load_module(f"{prefix}.draft.llama3_eagle3", required[2])
    return config_module.Eagle3Config, draft_module.Llama3Eagle3Drafter


def source_revision(source_root: Path) -> str:
    """读取已 checkout 的 AngelSlim revision；非 Git 目录显式拒绝。"""
    proc = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"无法读取 AngelSlim revision：{proc.stderr.strip()}")
    return proc.stdout.strip()


def target_fused_features(
    runner: ModelRunner, manager: BlockManager, token_ids: list[int]
):
    """以 target 的真实 EAGLE tap 取得每个 token 的融合特征。"""
    seq = Sequence(token_ids)
    seq.num_scheduled_tokens = seq.num_tokens
    if len(manager.free_block_ids) < seq.num_blocks:
        raise RuntimeError(
            f"KV block 不足：需 {seq.num_blocks}，剩 {len(manager.free_block_ids)}"
        )
    manager.allocate(seq, 0)
    try:
        input_ids, positions = runner.prepare_prefill([seq])
        get_context().logits_indices = torch.arange(
            seq.num_scheduled_tokens, device=input_ids.device
        )
        with torch.inference_mode():
            _, fused = runner.model(input_ids, positions, return_eagle_features=True)
        return fused, input_ids.device
    finally:
        reset_context()
        manager.deallocate(seq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3-4B"))
    parser.add_argument(
        "--eagle3-model", default=str(Path.home() / "huggingface/Qwen3-4B_eagle3")
    )
    parser.add_argument("--angelslim-source", required=True)
    parser.add_argument(
        "--prompt",
        default="The history of computing hardware spans centuries, from the abacus to modern electronic systems.",
    )
    parser.add_argument(
        "--draft-position-offset",
        type=int,
        default=0,
        help="对 myvllm draft RoPE position 加的诊断偏移，默认当前实现的 0",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.angelslim_source).resolve()
    revision = source_revision(source_root)
    Eagle3Config, Llama3Eagle3Drafter = load_angelslim_drafter(source_root)
    config = Config(
        args.model,
        enforce_eager=True,
        speculative=False,
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_num_batched_tokens=2048,
        max_model_len=2048,
    )
    runner = ModelRunner(config, 0, [])
    manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
        token_ids = tokenizer.encode(args.prompt)
        if len(token_ids) < 3:
            raise ValueError("prompt 至少需要 3 个 token")
        fused, device = target_fused_features(runner, manager, token_ids)

        source_config = Eagle3Config.from_pretrained(args.eagle3_model)
        # Transformers 5 将 checkpoint 的 null 规范化为默认 dict；v0.2 源码只接受 None。
        source_config.rope_scaling = None
        source = Llama3Eagle3Drafter(source_config, load_emb=False)
        missing, unexpected = source.load_state_dict(
            load_file(str(Path(args.eagle3_model) / "model.safetensors")), strict=False
        )
        unexpected_missing = [name for name in missing if name != "embed_tokens.weight"]
        if unexpected_missing or unexpected:
            raise RuntimeError(
                f"AngelSlim draft 权重未对齐：missing={unexpected_missing}, unexpected={unexpected}"
            )
        source.embed_tokens = runner.model.model.embed_tokens
        source = source.to(device=device, dtype=config.hf_config.dtype).eval()
        with torch.inference_mode():
            source_hidden, _, _ = source(
                fused[:-1].unsqueeze(0),
                input_ids=torch.tensor(token_ids[1:], device=device).unsqueeze(0),
                use_cache=True,
            )
            source_draft_ids = source.lm_head(source.norm(source_hidden)).argmax(
                dim=-1
            )[0]
            source_tokens = (source_draft_ids + source.d2t[source_draft_ids]).tolist()

        ours = (
            load_eagle3_checkpoint(
                args.eagle3_model, config.hf_config, runner.model.model.embed_tokens
            )
            .to(device=device, dtype=config.hf_config.dtype)
            .eval()
        )
        kv_cache = None
        ours_tokens = []
        with torch.inference_mode():
            for index in range(len(token_ids) - 1):
                draft, kv_cache = ours.forward_chain(
                    fused[index : index + 1],
                    token_ids[index + 1],
                    1,
                    index + 1 + args.draft_position_offset,
                    kv_cache,
                )
                ours_tokens.extend(draft)
        mismatches = [
            {"position": index, "angelslim": expected, "myvllm": actual}
            for index, (expected, actual) in enumerate(zip(source_tokens, ours_tokens))
            if expected != actual
        ]
        payload = {
            "angelslim_revision": revision,
            "positions": len(source_tokens),
            "mismatches": mismatches,
            "match_rate": 1 - len(mismatches) / len(source_tokens),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        write_result_document(
            args.output,
            payload,
            config={
                "model": args.model,
                "eagle3_model": args.eagle3_model,
                "angelslim_source": str(source_root),
                "angelslim_revision": revision,
                "prompt": args.prompt,
                "draft_position_offset": args.draft_position_offset,
            },
            dataset_fingerprint=fingerprint_dataset(
                {"token_ids": token_ids} for _ in [0]
            ),
            warmup=0,
            repeats=1,
        )
    finally:
        runner.exit()


if __name__ == "__main__":
    main()
