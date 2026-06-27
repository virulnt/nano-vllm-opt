"""从 pyproject.toml 与 uv.lock 推导 CI（CPU-only）安装清单。

CI 跑在没有 GPU 的 GitHub runner 上，不能直接 `uv sync`：项目依赖把 torch 钉在
cu128 索引，还带一个 flash-attn 的 CUDA wheel 直链，装完是数 GB 的 CUDA 运行时，
且 flash-attn 的扩展在 CPU 版 torch 上根本导入不了。CI 因此改装 CPU 版 torch 加
其余依赖，本脚本负责让这份清单**从事实源推导**而不是在 workflow 里手抄版本号。

分两组输出，因为它们来自不同索引：

- ``torch``：只有 torch 的 pin，workflow 用 ``--index-url .../whl/cpu`` 单独装；
- ``rest``：其余运行期依赖 + dev/eval extra + triton，走默认 PyPI。

triton 的 pin 不在 pyproject 里——它是 torch 的传递依赖，只有 cu128 wheel 才自带。
CPU wheel 不带，而 ``operators/*/triton/`` 下的 kernel 模块在模块级 import triton，
收集期就会失败，所以必须显式装，版本取自 ``uv.lock`` 里已解析的那个，与开发环境保持
一致。

用法::

    python scripts/ci_requirements.py torch   # -> torch==2.10.0
    python scripts/ci_requirements.py rest    # -> 每行一个 requirement
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# CI 装哪些 extra：dev 提供 pytest 与服务层测试依赖，eval 让 lm-eval adapter 的
# 纯逻辑用例也能进 CI（否则它们被 importorskip 整文件跳过）。
# 不装 quant：llmcompressor 与 torchvision 都绑 CUDA 轮子，CPU runner 用不上。
CI_EXTRAS = ("dev", "eval")

# CPU runner 上装不了也用不着的依赖。flash-attn 只是 benchmark 对照后端，
# 引擎默认 triton 路径不依赖它（myvllm/engine/kv_backend.py 里是惰性 import）。
EXCLUDED = {"flash-attn", "flash_attn"}

_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _canonical(requirement: str) -> str:
    """取 requirement 的规范化包名（PEP 503：小写，-/_/. 归一为 -）。"""
    match = _NAME_RE.match(requirement)
    if match is None:
        raise ValueError(f"无法解析 requirement: {requirement!r}")
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _load_pyproject() -> dict:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)


def _locked_version(package: str) -> str:
    """从 uv.lock 读取已解析版本；缺失即报错，不猜一个版本号。"""
    with (REPO_ROOT / "uv.lock").open("rb") as fh:
        lock = tomllib.load(fh)
    for entry in lock.get("package", []):
        if _canonical(entry["name"]) == _canonical(package):
            return entry["version"]
    raise SystemExit(f"uv.lock 中没有 {package}，无法推导 CI pin")


def _torch_requirement(project: dict) -> str:
    for requirement in project["dependencies"]:
        if _canonical(requirement) == "torch":
            return requirement.strip()
    raise SystemExit("pyproject.toml 的 dependencies 里没有 torch")


def _rest_requirements(project: dict) -> list[str]:
    requirements = [
        requirement.strip()
        for requirement in project["dependencies"]
        if _canonical(requirement) not in EXCLUDED | {"torch"}
    ]
    optional = project.get("optional-dependencies", {})
    for extra in CI_EXTRAS:
        if extra not in optional:
            raise SystemExit(f"pyproject.toml 缺少 optional-dependencies.{extra}")
        requirements += [
            requirement.strip()
            for requirement in optional[extra]
            if _canonical(requirement) not in EXCLUDED
        ]
    requirements.append(f"triton=={_locked_version('triton')}")

    seen, deduped = set(), []
    for requirement in requirements:
        if requirement not in seen:  # 同一 pin 在多个 extra 里重复出现（如 fastapi）
            seen.add(requirement)
            deduped.append(requirement)
    return deduped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("torch", "rest"))
    args = parser.parse_args(argv)

    project = _load_pyproject()["project"]
    if args.group == "torch":
        print(_torch_requirement(project))
    else:
        print("\n".join(_rest_requirements(project)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
