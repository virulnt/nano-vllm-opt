"""QuantScheme 数据类与执行方案匹配器（myvllm/quant/scheme.py）。

见 .superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md §3 §7。
"""

import ast
from pathlib import Path

import pytest

from myvllm.quant.scheme import (
    ExecutionPlan,
    OperandScheme,
    QuantScheme,
    UnsupportedQuantScheme,
    match_execution_plan,
    operand_scheme_from_raw,
)


def test_scheme_module_does_not_import_operators():
    """scheme.py 与 operators/ 之间的正交边界是静态可验证的（spec §7）。"""
    source = Path("myvllm/quant/scheme.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module] if node.module else []
        else:
            continue
        for name in names:
            assert not (name == "operators" or name.startswith("operators.")), (
                f"scheme.py 不得 import operators 符号，发现: {name}"
            )


def _int8_weights() -> dict:
    return {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False}


def _int8_activations() -> dict:
    return {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "token", "dynamic": True}


def _fp8_weights() -> dict:
    return {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel", "dynamic": False}


def _fp8_activations() -> dict:
    return {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "token", "dynamic": True}


def test_operand_scheme_from_raw_parses_int8():
    operand = operand_scheme_from_raw(_int8_weights())
    assert operand == OperandScheme(num_bits=8, dtype="int8", strategy="channel", symmetric=True, dynamic=False)


def test_operand_scheme_from_raw_parses_fp8():
    operand = operand_scheme_from_raw(_fp8_activations())
    assert operand == OperandScheme(num_bits=8, dtype="fp8_e4m3", strategy="token", symmetric=True, dynamic=True)


@pytest.mark.parametrize(
    "raw",
    [
        {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False},
        {"num_bits": 8, "type": "float8", "symmetric": True, "strategy": "channel", "dynamic": False},
        {"type": "int", "symmetric": True, "strategy": "channel", "dynamic": False},
        {"num_bits": 8, "type": "int", "strategy": "channel", "dynamic": False},
    ],
)
def test_operand_scheme_from_raw_rejects_unsupported_or_malformed(raw):
    with pytest.raises(UnsupportedQuantScheme):
        operand_scheme_from_raw(raw)


def test_match_execution_plan_int8():
    scheme = QuantScheme(
        weights=operand_scheme_from_raw(_int8_weights()),
        activations=operand_scheme_from_raw(_int8_activations()),
    )
    assert match_execution_plan(scheme) is ExecutionPlan.W8A8_INT8


def test_match_execution_plan_fp8():
    scheme = QuantScheme(
        weights=operand_scheme_from_raw(_fp8_weights()),
        activations=operand_scheme_from_raw(_fp8_activations()),
    )
    assert match_execution_plan(scheme) is ExecutionPlan.W8A8_FP8


def test_match_execution_plan_rejects_fp8_block_explicitly():
    weights = OperandScheme(
        num_bits=8,
        dtype="fp8_e4m3",
        strategy="block",
        symmetric=True,
        dynamic=False,
        block_structure="128x128",
    )
    activations = OperandScheme(
        num_bits=8,
        dtype="fp8_e4m3",
        strategy="group",
        symmetric=True,
        dynamic=True,
        group_size=128,
    )
    with pytest.raises(UnsupportedQuantScheme, match="FP8_BLOCK"):
        match_execution_plan(QuantScheme(weights=weights, activations=activations))


def test_match_execution_plan_rejects_mixed_dtype_combo():
    """权重 fp8、激活 int8 这种交叉组合不在匹配表内，必须显式拒绝不回退。"""
    scheme = QuantScheme(
        weights=operand_scheme_from_raw(_fp8_weights()),
        activations=operand_scheme_from_raw(_int8_activations()),
    )
    with pytest.raises(UnsupportedQuantScheme):
        match_execution_plan(scheme)


def test_match_execution_plan_rejects_wrong_strategy():
    weights = OperandScheme(
        num_bits=8,
        dtype="int8",
        strategy="tensor",
        symmetric=True,
        dynamic=False,
    )
    scheme = QuantScheme(weights=weights, activations=operand_scheme_from_raw(_int8_activations()))
    with pytest.raises(UnsupportedQuantScheme):
        match_execution_plan(scheme)
