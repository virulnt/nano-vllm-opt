"""CUDA/CUTLASS 主线与显式 Triton 对照实现之间的依赖边界。"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _import_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.append(node.module)
    return targets


def _module_import_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    targets: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.append(node.module)
    return targets


def test_operators_do_not_import_myvllm():
    offenders: list[str] = []
    for path in (ROOT / "operators").rglob("*.py"):
        if any(target == "myvllm" or target.startswith("myvllm.") for target in _import_targets(path)):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_cuda_operator_modules_do_not_import_triton():
    offenders: list[str] = []
    for path in (ROOT / "operators").rglob("*.py"):
        if "cuda" not in path.relative_to(ROOT / "operators").parts:
            continue
        if any("triton" in target.lower() for target in _import_targets(path)):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_split_merge_constants_depend_on_backend_neutral_module():
    neutral_module = "operators.mini_flash_attention.quantized_decode"
    expected = {
        "paged_decode_quantized_splitk.py": {
            "DECODE_NUM_WARPS",
            "MAX_QUANTIZED_DECODE_SPLITS",
        },
        "paged_decode_quantized_merge.py": {"MAX_QUANTIZED_DECODE_SPLITS"},
    }
    triton_dir = ROOT / "operators" / "mini_flash_attention" / "triton"

    for filename, required_names in expected.items():
        tree = ast.parse((triton_dir / filename).read_text(encoding="utf-8"))
        imported_names = {
            alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == neutral_module
            for alias in node.names
        }
        assert required_names <= imported_names


def test_layernorm_does_not_import_a_producer_backend_at_module_load():
    imports = _module_import_targets(ROOT / "myvllm/layers/layernorm.py")
    assert "operators.fused_quant.cuda" not in imports
    assert "operators.fused_quant.triton" not in imports


def test_importing_cuda_mainline_does_not_load_triton_implementations():
    modules = (
        "myvllm.engine.kv_backend",
        "myvllm.layers.activation",
        "myvllm.layers.layernorm",
        "myvllm.layers.linear",
        "myvllm.layers.quant",
        "myvllm.quant.backend",
        "operators.kv_cache.cuda.kernel",
        "operators.mini_flash_attention.cuda.kernel",
    )
    script = f"""
import importlib
import sys
for name in {modules!r}:
    importlib.import_module(name)
leaked = [name for name in sys.modules if name.startswith("operators.") and ".triton" in name]
if leaked:
    raise SystemExit("loaded Triton implementations: " + ", ".join(sorted(leaked)))
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)
