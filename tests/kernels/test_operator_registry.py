"""`operators/` 包结构与后端声明的一致性门禁。

被测对象是 `operators/` 的包结构本身，按 `.claude/rules/tests.md` 的"按主要被测对象
归类"落在 `tests/kernels/`。

分两档（理由见 spec §2.3）：结构级用例只读目录树与声明、不 import 任何后端子包，
因此能在无 GPU、无 Triton 的 CI runner 上跑；导入级用例标 `@pytest.mark.gpu`，
真正 import 每个声明的后端并取每个声明的入口。
"""

import importlib
from pathlib import Path

import pytest

from operators._registry import (
    BACKEND_SLOTS,
    OPERATOR_PACKAGES,
    Entry,
    OperatorSpec,
    iter_operators,
)

OPERATORS_DIR = Path(__file__).resolve().parents[2] / "operators"


def test_backend_slots_is_the_five_slot_taxonomy():
    assert BACKEND_SLOTS == ("pytorch", "triton", "cuda", "cutlass", "cute")


def test_operator_spec_declared_unions_backends_and_unsupported():
    spec = OperatorSpec(
        backends={"pytorch": {"ref": Entry("oracle", "float64 精确累加")}},
        unsupported={"cute": "未实现"},
    )
    assert spec.declared == frozenset({"pytorch", "cute"})


def test_every_operator_package_exports_a_spec():
    specs = iter_operators()
    assert set(specs) == set(OPERATOR_PACKAGES)


def test_declared_slots_are_all_legal():
    for name, spec in iter_operators().items():
        illegal = spec.declared - set(BACKEND_SLOTS)
        assert not illegal, f"{name} 声明了非法槽位：{sorted(illegal)}"


def test_backends_and_unsupported_do_not_overlap():
    for name, spec in iter_operators().items():
        overlap = set(spec.backends) & set(spec.unsupported)
        assert not overlap, f"{name} 同一槽位既声明实现又声明未实现：{sorted(overlap)}"


def _backend_dirs(operator: str) -> set[str]:
    """磁盘上该算子族的后端子目录名，排除 __pycache__ 与非包目录。"""
    root = OPERATORS_DIR / operator
    return {
        child.name
        for child in root.iterdir()
        if child.is_dir() and child.name != "__pycache__"
    }


def test_operator_packages_covers_every_operator_dir_on_disk():
    """写死的包名列表不得漏掉磁盘上任何算子族目录。"""
    on_disk = {
        child.name
        for child in OPERATORS_DIR.iterdir()
        if child.is_dir() and child.name != "__pycache__"
    }
    assert on_disk == set(OPERATOR_PACKAGES), (
        f"磁盘目录 {sorted(on_disk)} 与 OPERATOR_PACKAGES {sorted(OPERATOR_PACKAGES)} 不一致"
    )


def test_declared_backends_exist_on_disk():
    for name, spec in iter_operators().items():
        missing = set(spec.backends) - _backend_dirs(name)
        assert not missing, f"{name} 声明了不存在的后端目录：{sorted(missing)}"
        for backend in spec.backends:
            init = OPERATORS_DIR / name / backend / "__init__.py"
            assert init.is_file(), f"{name}/{backend} 缺 __init__.py，不是可导入的包"


def test_every_backend_dir_on_disk_is_declared():
    """挡住空目录与漏登记：磁盘上多出来的后端目录必须出现在声明里。"""
    for name, spec in iter_operators().items():
        undeclared = _backend_dirs(name) - spec.declared
        assert not undeclared, (
            f"{name} 有未声明的后端目录 {sorted(undeclared)}；"
            "要么补进 SPEC.backends，要么记进 SPEC.unsupported，要么删掉"
        )


def test_every_operator_has_an_oracle_and_only_legal_roles():
    legal = {"oracle", "production", "study", "eval"}
    for name, spec in iter_operators().items():
        roles = {
            entry.role for entries in spec.backends.values() for entry in entries.values()
        }
        assert roles <= legal, f"{name} 出现非法 role：{sorted(roles - legal)}"
        assert "oracle" in roles, f"{name} 没有任何 oracle 入口，无法对拍"


def test_every_unsupported_slot_has_a_nonempty_reason():
    for name, spec in iter_operators().items():
        for backend, reason in spec.unsupported.items():
            assert reason.strip(), f"{name}/{backend} 的 unsupported 理由为空"


@pytest.mark.gpu
def test_declared_backends_are_importable():
    for name, spec in iter_operators().items():
        for backend in spec.backends:
            importlib.import_module(f"operators.{name}.{backend}")


@pytest.mark.gpu
def test_declared_entries_are_reachable():
    for name, spec in iter_operators().items():
        for backend, entries in spec.backends.items():
            module = importlib.import_module(f"operators.{name}.{backend}")
            for entry_name in entries:
                assert hasattr(module, entry_name), (
                    f"operators.{name}.{backend} 没有声明的入口 {entry_name}"
                )
