"""SM89 / SM120 Draft Head：复用 FP8 GEMM 主循环，仅写 tile maxima，再归约全行。"""

from functools import cache, lru_cache

import torch

from .kernel import _RASTER, _TILES, _check_inputs, _counters, _cu_stream, _device_info, _plan


def _version(device: torch.device) -> str:
    arch = _device_info(device.index)[0] if device.type == "cuda" else None
    if arch == (8, 9):
        return "sm80"
    if arch == (12, 0):
        return "sm120"
    raise RuntimeError("FP8 GEMM+Argmax 只支持 SM89 或 SM120")


@lru_cache(maxsize=4096)
def _fused_plan(m, n, k, tile, version, splits, index):
    # 4070 SUPER 上 m16w4_p4 让两个 CTA 可同时驻留，且没有 BK=64 候选的冷权重回退。
    # 只覆盖实测 Draft 形状，不影响通用 GEMM、SM120 或显式 tile/split-K 对照。
    if (version == "sm80" and tile is None and splits is None and 1 <= m <= 16
            and n in (8192, 16384, 32768, 248320) and k in (2560, 4096)
            and _device_info(index)[1] == "NVIDIA GeForce RTX 4070 SUPER"):
        tile = "m16w4_p4"
    # 5090 全词表 Draft Head 实测；不外推子词表、其他批大小或用户显式指定的 plan。
    if (version == "sm120" and tile is None and splits is None and m in (1, 4)
            and (n, k) == (248320, 4096) and _device_info(index)[1] == "NVIDIA GeForce RTX 5090"):
        tile, splits = "m16n256", 1
    return _plan(m, n, k, tile, version, splits, index)


@cache
def _compile(device, version, tile, even, splits):
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FP8 GEMM+Argmax 必须在 CUDA graph capture 前按相同分档预热")
        return _compile_on_device(version, tile, even, splits)


def _compile_on_device(version, tile, even, splits):
    import cutlass
    from cutlass import cute
    from cutlass.cute.runtime import make_ptr

    if version == "sm80":
        from .sm80 import Fp8GemmKernel, TileConfig

        kernel = Fp8GemmKernel(TileConfig(*_TILES[tile]), cutlass.BFloat16, even, splits, argmax=True)
    else:
        from .sm120 import Fp8GemmKernel, TileConfig

        kernel = Fp8GemmKernel(TileConfig(*_TILES[tile]), cutlass.BFloat16, splits, argmax=True)
    types = (cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, cutlass.Float32, cutlass.Float32,
             cutlass.Int32, cutlass.Float32, cutlass.Int32)
    alignments = (16, 16, 4, 4, 4, 16, 4)
    ptrs = [make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)
            for dtype, align in zip(types, alignments, strict=True)]
    ints = [cutlass.Int32(128)] * 5 + [cutlass.Int32(1)] * 2
    args = [*ptrs, *ints, _cu_stream(0), cutlass.Int32(128)]
    if version == "sm80":
        args.append(make_ptr(cutlass.Int64, 16, cute.AddressSpace.gmem, assumed_align=8))
    return cute.compile(kernel, *args, options="--enable-tvm-ffi")


def warmup_fp8_gemm_argmax(weight: torch.Tensor, max_rows: int) -> int:
    """预编译服务中可能用到的分档；返回临时空间最大的 M，供调用者用真实路径预热。"""
    device = weight.device
    version = _version(device)
    if max_rows < 1:
        raise ValueError("max_rows 必须为正整数")
    n, k = weight.shape
    peak_bytes, peak_rows = -1, max_rows
    with torch.cuda.device(device):
        for m in range(1, max_rows + 1):
            tile, even, splits, _, bn = _fused_plan(m, n, k, None, version, None, device.index)
            _compile(device, version, tile, even, splits)
            if splits > 1:
                _counters(device)
            tiles = (n + bn - 1) // bn
            # 每行 A8/scale、两份归约输出及可选 split-K FP32 workspace 的上界。
            bytes_needed = m * (k + 4 + 8 * tiles + 8 + (4 * splits * tiles * bn if splits > 1 else 0))
            if bytes_needed >= peak_bytes:
                peak_bytes, peak_rows = bytes_needed, m
    return peak_rows


def fp8_gemm_argmax(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    valid_n: int | None = None,
    tile: str | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """返回 BF16 舍入后的逐行 argmax（本地列号 int64），不写出全词表 logits。

    输入及对齐要求与 FP8 GEMM 相同。valid_n 是未补齐的词表长度；其后的列不参与比较。
    split-K 复用原 GEMM 的 FP32 workspace/计数器，遵循同设备单 compute stream 契约。
    """
    _check_inputs(a, b, a_scale, b_scale, torch.bfloat16)
    version = _version(a.device)
    rows, k = a.shape
    n = b.size(0)
    valid_n = n if valid_n is None else valid_n
    if type(valid_n) is not int or not 0 < valid_n <= n:
        raise ValueError("valid_n 必须在 [1,N] 内")
    if tile is not None and tile not in _TILES:
        raise ValueError(f"未知 CuTe FP8 tile: {tile!r}")
    if splits is not None and (type(splits) is not int or splits < 1):
        raise ValueError("splits 必须是正整数")
    if not rows:
        return torch.empty(0, dtype=torch.int64, device=a.device)

    device = a.device
    tile, even, splits, k_per, bn = _fused_plan(rows, n, k, tile, version, splits, device.index)
    tiles_n = (n + bn - 1) // bn
    compiled = _compile(device, version, tile, even, splits)
    pairs = torch.empty((rows, tiles_n, 2), device=device, dtype=torch.int32)
    if splits > 1:
        ws = torch.empty((splits, rows, tiles_n * bn), dtype=torch.float32, device=device)
        cnt = _counters(device)
    else:
        ws = cnt = pairs  # 不切 K 时，两枚指针不会被设备代码访问。
    stream = torch._C._cuda_getCurrentRawStream(device.index)
    args = (
        a.data_ptr(), b.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(), pairs.data_ptr(),
        ws.data_ptr(), cnt.data_ptr(), rows, n, k, a.stride(0), b.stride(0),
        _RASTER.get(tile, 1), k_per, stream, valid_n,
    )
    if version == "sm80":
        output = torch.empty(rows, device=device, dtype=torch.int64)
        compiled(*args, output.data_ptr())
        return output

    from operators.sampling.cute.argmax import reduce_argmax_tiles

    with torch.cuda.device(device):
        compiled(*args)
    return reduce_argmax_tiles(pairs)
