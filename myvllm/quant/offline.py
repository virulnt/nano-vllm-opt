"""离线 W8A8 公共入口；shell 只转发参数，算法与产物协议留在 Python 包内。

默认 FP8 → RTN（无校准）、INT8 → GPTQ（需校准）；两者均不平滑、动态 per-token 激活。
已有 GPTQ / SmoothQuant 实验仍可直接调用 `gptq` 模块，不改变引擎加载协议。
"""

import argparse
from pathlib import Path

from myvllm.quant.common import DEFAULT_MODEL, SCHEMES
from myvllm.quant.gptq import CALIB_SAMPLES, CALIB_SEQLEN

_DEFAULT_METHODS = {"w8a8_fp8": "rtn", "w8a8_int8": "gptq"}
_METHODS = ("rtn", "gptq")


def quantize(
    source: str | Path,
    output: str | Path,
    *,
    scheme: str,
    method: str | None = None,
    num_samples: int | None = None,
    seq_len: int | None = None,
    seed: int | None = None,
) -> None:
    """从本地 HF 模型目录导出引擎可加载的 compressed-tensors 产物。

    Args:
        source: 原精度 checkpoint 目录。
        output: 不存在或为空的输出目录，拒绝覆盖已有产物。
        scheme: `w8a8_fp8` 或 `w8a8_int8`，与引擎 Config 一致。
        method: None 按 scheme 选择默认算法，也可显式选择 RTN 或 GPTQ，不自动 fallback。
        num_samples: GPTQ 校准片段数，默认 512；RTN 不接受此参数。
        seq_len: GPTQ 每条片段长度，默认 1024；RTN 不接受此参数。
        seed: GPTQ 样本顺序种子，默认 0；RTN 不接受此参数。

    Raises:
        ValueError: 方案、算法、校准参数、架构或输出目录不合法。
        ImportError: 执行量化时缺少相应可选工具链。
    """
    if scheme not in SCHEMES:
        raise ValueError(f"量化方案只支持 {tuple(SCHEMES)}，实际为 {scheme!r}")
    method = _DEFAULT_METHODS[scheme] if method is None else method
    if method not in _METHODS:
        raise ValueError(f"量化方法只支持 {_METHODS}，实际为 {method!r}")
    if method == "rtn":
        if any(value is not None for value in (num_samples, seq_len, seed)):
            raise ValueError("RTN 不使用校准数据，不能设置 num_samples、seq_len 或 seed")
        from myvllm.quant.rtn import run_rtn

        run_rtn(source, output, scheme=scheme)
    else:
        from myvllm.quant.gptq import run_gptq

        num_samples = CALIB_SAMPLES if num_samples is None else num_samples
        seq_len = CALIB_SEQLEN if seq_len is None else seq_len
        seed = 0 if seed is None else seed
        run_gptq(source, output, scheme=scheme, num_samples=num_samples, seq_len=seq_len, seed=seed)


def main(argv: list[str] | None = None) -> int:
    """解析统一量化 CLI；--help 无需可选量化工具链 llmcompressor / datasets。"""
    parser = argparse.ArgumentParser(description="离线 W8A8：FP8 默认 RTN，INT8 默认 GPTQ，激活动态 per-token")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"源模型目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--output", type=Path, required=True, help="输出目录，必须不存在或为空")
    parser.add_argument("--scheme", required=True, choices=tuple(SCHEMES))
    parser.add_argument("--method", choices=_METHODS, help="默认 FP8 用 rtn，INT8 用 gptq")
    parser.add_argument("--calib-samples", type=int, help=f"仅 GPTQ，默认 {CALIB_SAMPLES}")
    parser.add_argument("--calib-seqlen", type=int, help=f"仅 GPTQ，默认 {CALIB_SEQLEN}")
    parser.add_argument("--seed", type=int, help="仅 GPTQ，默认 0")
    args = parser.parse_args(argv)
    quantize(args.model, args.output, scheme=args.scheme, method=args.method,
             num_samples=args.calib_samples, seq_len=args.calib_seqlen, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
