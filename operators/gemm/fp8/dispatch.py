"""CuTe FP8 GEMM 的 Torch 入口。通用分档沿用 CUTLASS 阈值，5090 的 9B 投影优先用实测表。"""

from __future__ import annotations

from functools import cache, lru_cache
from importlib import import_module
from typing import Any

import torch

from .tiles import TILE_CONFIGS, TileConfig

__all__ = ["TILE_IDS", "fp8_gemm", "select_tile", "warmup"]

# 通用档与架构特定候选共同参与分档；扫描脚本可向此表注入候选。
_TILES = {
    **TILE_CONFIGS,
    # BM=64/96：只由 RTX 5090 分档表选用，补 32 行与 128 行之间的 M 方向粒度。
    "m64n64": (64, 64, 128, 5, 2, 2),
    "m64n128": (64, 128, 128, 4, 2, 2),
    "m64n256": (64, 256, 64, 4, 2, 4),
    "m96n128": (96, 128, 128, 3, 2, 2),
    "m80n64": (80, 64, 128, 4, 1, 4),
    "m80n128": (80, 128, 128, 3, 1, 4),
    # sm120 TMA 专用：同 CTA tile、MMA warp 加倍，仅 RTX 5090 分档表选用。
    "m16w4": (16, 64, 128, 5, 1, 4),
    # SM120 缩短 split 流水；SM89 的小批 Draft Argmax 可少用一阶段 smem。
    "m16w4_p4": (16, 64, 128, 4, 1, 4),
    "m32w8": (32, 64, 128, 5, 2, 4),
    "m64n64w8": (64, 64, 128, 5, 2, 4),
    "m64n128w8": (64, 128, 128, 4, 2, 4),
    "m96n128w8": (96, 128, 128, 3, 2, 4),
    "widew8": (128, 64, 128, 3, 4, 2),
    # sm120 decode 档：TMA 不受 cp.async 线程搬运量约束；BK=64 为宽 BN 留出 smem。
    # 部分排布不满足 sm80 的线程约束。
    "m16n128": (16, 128, 128, 5, 1, 4),
    "m16n128w8": (16, 128, 128, 5, 1, 8),
    "m32n128": (32, 128, 128, 4, 2, 2),
    "m32n128w8": (32, 128, 128, 4, 2, 4),
    "m64n128k64w8": (64, 128, 64, 4, 2, 4),
    "m16n256": (16, 256, 64, 5, 1, 8),
    "m32n256": (32, 256, 64, 4, 2, 4),
    "m64n256w8": (64, 256, 64, 4, 2, 4),
    # 4 warp、smem 42 KB：每个 SM 可驻留两个 CTA，一个的 epilogue 与另一个的主循环重叠。
    "m96n128k64w4": (96, 128, 64, 3, 1, 4),
}
TILE_IDS = tuple(_TILES)

# 4070 SUPER / Qwen3.5-4B 的 65..80 个验证 token：减少 BM=128 的尾块开销，保留 BK 和累加顺序。
_RTX4070S_M80_PLAN = {
    (64, 2560): "m80n64",
    (1024, 2560): "m80n64",
    (2560, 4096): "m80n64",
    (2560, 9216): "m80n64",
    (8192, 2560): "m80n64",
    (12288, 2560): "m80n128",
    (18432, 2560): "m80n128",
}

# 对应 CUTLASS 的 GemmIdentityThreadblockSwizzle<1>：blockIdx.x 走 M、blockIdx.y 走 N。
# vllm_n4k_streamk 在 CUTLASS 里只改变 CTA 遍历顺序（不切 K），这里用 M 方向分组光栅化近似。
_RASTER = {"vllm_n4k_streamk": 8}
_MAX_GRID_YZ = 65535

_STREAMK_RASTER_MIN_M = 4096
# RTX 5090 表外大 M：按 wave 数 * BM * BN * 成本系数选 tile。
_RTX5090_WAVE_COST = (
    ("m32", 32, 64, 1.259),
    ("wide", 128, 64, 0.840),
    ("vllm_big", 128, 128, 0.763),
    ("widew8", 128, 64, 0.800),
)

# RTX 5090 / 9B：(N,K) -> [(max_m,tile,splits), ...]，取首个 max_m >= M 的档。
# 表覆盖 M<=2048；超出表尾或形状不匹配时走 _select_rtx5090，不切 K。
_RTX5090_PLAN: dict[tuple[int, int], tuple[tuple[int, str, int], ...]] = {
    (64, 4096): ((48, "m16w4", 8), (56, "m16w4", 6), (88, "m16w4", 8), (96, "m16w4", 6), (160, "m16w4", 8), (208, "m16w4", 6), (256, "m16w4", 8), (416, "m16w4", 6), (432, "m16w4", 4), (448, "m16w4", 6), (512, "m32w8", 8), (1344, "m32w8", 4), (1536, "m32w8", 2), (1800, "m64n64w8", 4), (2016, "m64n64", 4), (2047, "m64n64w8", 2), (2048, "m64n64w8", 4)),
    (1024, 4096): ((12, "m16w4", 6), (16, "m16w4", 4), (24, "m16w4_p4", 6), (32, "m16w4", 4), (48, "m16w4", 2), (64, "m32w8", 4), (160, "m32w8", 2), (320, "m64n64w8", 2), (640, "m64n64w8", 1), (672, "m32w8", 1), (864, "m96n128w8", 2), (1344, "m64n128w8", 1), (2016, "m96n128w8", 1), (2048, "vllm_big", 1)),
    (4096, 4096): ((2, "m16w4", 1), (4, "m32w8", 1), (32, "m16n128w8", 1), (48, "m16n128", 1), (64, "m32n128", 2), (96, "m32n128w8", 1), (128, "m64n64w8", 1), (192, "m96n128w8", 2), (320, "m64n128w8", 1), (480, "m96n128w8", 1), (640, "vllm_big", 1), (832, "m64n64w8", 1), (960, "m96n128w8", 1), (1088, "m64n64w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n64w8", 1), (1664, "widew8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (4096, 12288): ((1, "m16n128", 2), (2, "m16n128w8", 2), (4, "m16n128", 2), (8, "m32", 2), (16, "m16w4", 2), (32, "m32", 2), (64, "m64n64w8", 2), (80, "m96n128w8", 3), (128, "m64n64w8", 1), (192, "m96n128w8", 2), (320, "m64n128w8", 1), (480, "m96n128w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 2), (736, "m64n64w8", 1), (768, "widew8", 2), (800, "m64n64w8", 1), (832, "m64n128w8", 2), (960, "m96n128w8", 1), (1056, "m64n64w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 2), (1664, "m64n128w8", 1), (1728, "m96n128w8", 2), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (8192, 4096): ((2, "m16w4", 1), (4, "m16n128w8", 1), (16, "m16w4", 1), (24, "m32", 1), (32, "m32w8", 1), (56, "m32n128w8", 1), (64, "m64n64w8", 1), (128, "m64n128w8", 1), (192, "m96n128w8", 1), (256, "vllm_big", 1), (320, "m64n256", 1), (384, "m64n64w8", 1), (480, "m96n128w8", 1), (512, "m64n64w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (704, "m64n64w8", 1), (832, "m64n128w8", 1), (896, "vllm_big", 1), (960, "m64n256", 1), (1152, "m64n128w8", 1), (1248, "m96n128w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 1), (1664, "vllm_big", 1), (1728, "m96n128w8", 1), (1856, "m64n128w8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (12288, 4096): ((16, "m16n128w8", 1), (24, "m32n256", 1), (28, "m32n128w8", 1), (32, "m32n256", 1), (64, "m64n128k64w8", 1), (96, "m96n128w8", 1), (128, "m64n64w8", 1), (192, "m64n256", 1), (256, "m64n64w8", 1), (288, "m96n128w8", 1), (320, "m64n128w8", 1), (384, "vllm_big", 1), (448, "m64n256", 1), (480, "m96n128w8", 1), (511, "m64n128w8", 1), (512, "m64n128k64w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (768, "m64n128w8", 1), (896, "vllm_big", 1), (960, "m96n128w8", 1), (1024, "vllm_big", 1), (1088, "m64n256", 1), (1152, "m96n128w8", 1), (1216, "m64n128w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1408, "widew8", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 1), (1536, "vllm_big", 1), (1632, "m96n128w8", 1), (1664, "widew8", 1), (1792, "vllm_big", 1), (1824, "m96n128w8", 1), (1920, "m64n128w8", 1), (1984, "m64n256", 1), (2048, "m96n128k64w4", 1)),
    (24576, 4096): ((16, "m16n256", 1), (32, "m32n256", 1), (64, "m64n256w8", 1), (80, "m32n128w8", 1), (96, "m32n128", 1), (128, "m64n64w8", 1), (192, "m64n256", 1), (256, "m64n128w8", 1), (320, "m64n256", 1), (384, "widew8", 1), (448, "m64n256", 1), (480, "m96n128w8", 1), (512, "vllm_big", 1), (576, "m96n128w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (704, "m64n128w8", 1), (896, "vllm_big", 1), (1024, "m64n128w8", 1), (1056, "m96n128w8", 1), (1088, "m64n256", 1), (1152, "m96n128w8", 1), (1216, "m64n256", 1), (1248, "m96n128w8", 1), (1280, "vllm_big", 1), (1792, "m64n256", 1), (1824, "m96n128w8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "vllm_big", 1)),
}


def _rtx5090_plan(m: int, n: int, k: int) -> tuple[str, int] | None:
    for max_m, tile, splits in _RTX5090_PLAN.get((n, k), ()):
        if m <= max_m:
            return tile, splits
    return None

_COMPILED: dict[tuple, Any] = {}
_VERSIONS = ("sm80", "sm120")


def _default_version(index: int) -> str:
    """sm_120 选 TMA，其余选 cp.async；执行与 warmup 必须选同一版本，缓存不能跨版本复用。"""
    return "sm120" if _device_info(index)[0][0] == 12 else "sm80"

# 每设备共用零初始化计数器，由最后到达的 CTA 复位；同设备的 split-K launch 不得并发。
_SPLIT_COUNTERS = 1 << 16
_COUNTERS: dict[int, torch.Tensor] = {}


def _select_sm89(m: int, n: int, k: int) -> str:
    # sm_89 的大 M、4096<N<=8192 改用 vllm_big，不沿用 CUTLASS 的 vllm_n8k。
    if m <= 64:
        return "m32"
    if m <= 512:
        return "wide"
    return _select_large(m, n, k)


def _select_large(m: int, n: int, k: int) -> str:
    # 两种架构的大 M 通用分档沿用 CUTLASS 阈值，但都排除 vllm_n8k。
    if n <= 4096:
        return "vllm_n4k_streamk" if (k >= 8192 and m > _STREAMK_RASTER_MIN_M) else "vllm_n4k"
    return "vllm_big"


def _select_sm120(m: int, n: int, k: int) -> str:
    if n <= 128 and m <= 1024:
        return "m32"
    if m <= 64:
        return "m32"
    if m <= 128:
        return "m32" if n <= 6144 else "vllm_big"
    if m <= 256:
        return "wide" if n <= 6144 else "vllm_big"
    if m <= 512:
        return "vllm_big"
    return _select_large(m, n, k)


def _select_rtx5090(m: int, n: int, k: int, sm_count: int) -> str:
    planned = _rtx5090_plan(m, n, k)
    if planned is not None:
        return planned[0]
    if k not in (4096, 12288):
        return _select_sm120(m, n, k)
    if n <= 128:
        return "m32"
    if m <= 128:
        if k == 4096 and n in (8192, 24576) and m > 64:
            return "m32" if m <= 96 else "wide"
        return _select_sm120(m, n, k)
    # 大 M 的 K=12288 投影保留按 M 分组光栅化的 vllm_n4k_streamk；其余大 M 也按 wave 模型选。
    if m > _STREAMK_RASTER_MIN_M and n <= 4096 and k >= 8192:
        return _select_sm120(m, n, k)
    best, best_cost = "", float("inf")
    for tile, bm, bn, cost in _RTX5090_WAVE_COST:
        ctas = -(-m // bm) * -(-n // bn)
        waves = -(-ctas // sm_count)
        if waves * bm * bn * cost < best_cost:
            best, best_cost = tile, waves * bm * bn * cost
    return best


@cache
def _device_info(index: int) -> tuple[tuple[int, int], str, int]:
    prop = torch.cuda.get_device_properties(index)
    return (prop.major, prop.minor), prop.name, prop.multi_processor_count


def select_tile(m: int, n: int, k: int, device: torch.device | int | None = None) -> str:
    """返回 ``(M, N, K)`` 在指定设备上自动分档选中的 tile id。"""
    index = device.index if isinstance(device, torch.device) else device
    return _select_tile(m, n, k, index if index is not None else torch.cuda.current_device())


def _select_tile(m: int, n: int, k: int, index: int) -> str:
    capability, name, sm_count = _device_info(index)
    if capability[0] == 12:
        if name == "NVIDIA GeForce RTX 5090":
            return _select_rtx5090(m, n, k, sm_count)
        return _select_sm120(m, n, k)
    if (capability == (8, 9) and name == "NVIDIA GeForce RTX 4070 SUPER" and 64 < m <= 80
            and (tile := _RTX4070S_M80_PLAN.get((n, k)))):
        return tile
    return _select_sm89(m, n, k)


def _check_inputs(a, b, a_scale, b_scale, out_dtype) -> None:
    tensors = (a, b, a_scale, b_scale)
    if not all(t.is_cuda for t in tensors):
        raise ValueError("operators.gemm.fp8 requires CUDA inputs")
    if not all(t.device == a.device for t in tensors):
        raise ValueError("operators.gemm.fp8 requires all inputs on one CUDA device")
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError("a/b must have dtype float8_e4m3fn")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("expected a[M,K], b[N,K] with matching K")
    if a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError("a/b must be contiguous along K")
    for scale, rows in ((a_scale, a.shape[0]), (b_scale, b.shape[0])):
        if scale.dtype != torch.float32 or scale.ndim != 1 or scale.numel() != rows or not scale.is_contiguous():
            raise ValueError("expected contiguous float32 scales [M] and [N]")
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be torch.bfloat16 or torch.float16")
    m, k = a.shape
    n = b.shape[0]
    # cp.async 与输出写回都是 16 B 向量：K 按 16 个 FP8、N 按 8 个 16 位输出对齐，不做标量尾处理。
    if k == 0 or k % 16 or n % 8:
        raise ValueError("CuTe FP8 GEMM requires positive K multiple of 16 and N multiple of 8")
    # 首地址与行距都要 16 B 对齐，包括带 storage_offset 的视图。
    if m and n and any(t.data_ptr() % 16 or t.stride(0) % 16 for t in (a, b)):
        raise ValueError("a/b pointers and row strides must be 16-byte aligned")
    if max(m, n, k, a.stride(0), b.stride(0)) >= 2**31 or m * n >= 2**31:
        raise ValueError("CuTe FP8 GEMM uses 32-bit indexing; shape or stride too large")


def _compile(tile: str, out_dtype: torch.dtype, even: bool, version: str, splits: int = 1, *, argmax: bool = False):
    try:
        import cutlass
        from cutlass import cute
        from cutlass.cute.runtime import make_ptr
    except ImportError as exc:
        raise RuntimeError("CuTe FP8 GEMM requires the nvidia-cutlass-dsl dependency pinned in pyproject.toml") from exc
    implementation = import_module(f".{version}", __package__)
    cfg = TileConfig(*_TILES[tile])
    dsl_out = cutlass.BFloat16 if out_dtype == torch.bfloat16 else cutlass.Float16
    kernel_args = (cfg, dsl_out, even, splits) if version == "sm80" else (cfg, dsl_out, splits)
    gemm = implementation.Fp8GemmKernel(*kernel_args, argmax=argmax)
    gmem = cute.AddressSpace.gmem
    # 地址只用于类型推导；argmax 写 int32 pair 而非 16 B 向量化的 logits。
    out_type = (cutlass.Int32, 4) if argmax else (dsl_out, 16)
    signature = (
        (cutlass.Float8E4M3FN, 16), (cutlass.Float8E4M3FN, 16),
        (cutlass.Float32, 4), (cutlass.Float32, 4), out_type,
        (cutlass.Float32, 16), (cutlass.Int32, 4),
    )
    ptrs = [make_ptr(dtype, 16, gmem, assumed_align=align) for dtype, align in signature]
    ints = [cutlass.Int32(128)] * 5 + [cutlass.Int32(1)] * 2
    args = [*ptrs, *ints, _cu_stream(0)]
    if argmax:
        args.append(cutlass.Int32(128))  # valid_n：补齐的列不参加比较。
        if version == "sm80":
            args.append(make_ptr(cutlass.Int64, 16, gmem, assumed_align=8))
    # TVM-FFI 用 Python int 传指针、整数和 stream，避免逐参数构造 DSL 对象。
    return cute.compile(gemm, *args, options="--enable-tvm-ffi")


def _cu_stream(handle: int):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(handle)


def _launch_raster(tile: str, tiles_n: int) -> int:
    # 超宽投影把更多 N 方向的 tile 放入 grid.x，保留原分档在常规形状上的遍历顺序。
    return max(_RASTER.get(tile, 1), -(-tiles_n // _MAX_GRID_YZ))


def _auto_splits(m: int, n: int, k: int, tile: str, arch: tuple[int, int], name: str) -> int:
    """自动 split-K 段数；1 表示不切 K。只有 5090 分档表内、且 tile 与表中一致时才切 K。"""
    if arch[0] == 12 and name == "NVIDIA GeForce RTX 5090":
        planned = _rtx5090_plan(m, n, k)
        if planned is not None and planned[0] == tile:
            return planned[1]
    return 1


def _counters(device: torch.device) -> torch.Tensor:
    index = device.index
    buf = _COUNTERS.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up CuTe split-K GEMM outside CUDA graph capture before calling it")
        buf = _COUNTERS[index] = torch.zeros(_SPLIT_COUNTERS, dtype=torch.int32, device=device)
    return buf


@lru_cache(maxsize=8192)
def _plan(m: int, n: int, k: int, tile: str | None, version: str, splits: int | None, index: int):
    """纯 Python 的执行计划：(tile, 是否整除, split 段数, 每段 k-tile 数, BN)；不编译、不分配。"""
    arch, name, _ = _device_info(index)
    tile = tile or _select_tile(m, n, k, index)
    bm, bn, bk = _TILES[tile][:3]
    # sm80 的无谓词路径与同档位通用路径保持相同累加顺序；sm120 的边界由 TMA 处理，不分整除。
    even = version == "sm80" and m % bm == 0 and n % bn == 0 and k % bk == 0
    k_tiles = -(-k // bk)
    if splits is None:
        splits = _auto_splits(m, n, k, tile, arch, name)
    splits = min(splits or 1, k_tiles)
    k_per = -(-k_tiles // splits)
    splits = -(-k_tiles // k_per)  # 保证每个 split 非空
    if splits > _MAX_GRID_YZ:
        raise ValueError(f"split-K 段数 {splits} 超过 CUDA grid.z 上限 {_MAX_GRID_YZ}")
    if splits > 1 and -(-m // bm) * -(-n // bn) > _SPLIT_COUNTERS:
        raise ValueError(f"split-K 只支持至多 {_SPLIT_COUNTERS} 个输出 tile")
    return tile, even, splits, k_per, bn


def _key(version, tile, out_dtype, even, arch, splits):
    return (version, tile, out_dtype, even, arch, splits)


def warmup(
    shapes, max_m: int, out_dtype: torch.dtype = torch.bfloat16, device=None, version: str | None = None
) -> int:
    """为 ``(N, K)`` 集合与 M ∈ [1, max_m] 预编译自动分档会用到的全部 (tile, 整除, 切 K) 组合。

    CUDA graph capture 内不能首次编译，也不能首次分配 split-K 计数器；引擎在 capture 前调用。
    每个新组合用一次真实形状的 GEMM 触发编译（输入为零），之后对任意同组合形状复用。

    Returns:
        本次新编译的组合数。
    """
    index = torch.cuda.current_device() if device is None else torch.device("cuda", device).index
    first: dict[tuple, tuple[int, int, int]] = {}
    arch = _device_info(index)[0]
    ver = version or _default_version(index)
    for n, k in sorted(set(shapes)):
        for m in range(1, max_m + 1):
            tile, even, splits, _, _ = _plan(m, n, k, None, ver, None, index)
            first.setdefault(_key(ver, tile, out_dtype, even, arch, splits), (m, n, k))
    built = 0
    dev = torch.device("cuda", index)
    for key, (m, n, k) in first.items():
        if key in _COMPILED:
            continue
        a = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device=dev)
        b = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=dev)
        s_a = torch.ones(m, dtype=torch.float32, device=dev)
        s_b = torch.ones(n, dtype=torch.float32, device=dev)
        fp8_gemm(a, b, s_a, s_b, out_dtype, version=ver)
        built += 1
    torch.cuda.synchronize(dev)
    return built


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    tile: str | None = None,
    *,
    version: str | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """计算 ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: [M, K] CUDA float8_e4m3fn，K 连续；允许 16 B 对齐行距的视图。
        b: [N, K] CUDA float8_e4m3fn，K 连续，与 Linear 权重布局相同。
        a_scale: [M] 连续 CUDA FP32 per-token scale。
        b_scale: [N] 连续 CUDA FP32 per-output-channel scale。
        out_dtype: 输出 dtype，仅 BF16 或 FP16。
        tile: 显式 tile id（见 ``TILE_IDS``）；``None`` 按 ``select_tile`` 自动分档。换档只改变
            分块与 FP32 累加顺序，不改变 scale-only 数学契约。
        version: 指定 sm80 / sm120 实现；默认按设备选择。
        splits: 显式 split-K 段数；默认按分档选择。

    Returns:
        [M, N] 连续 CUDA 张量。输入不修改；M/N 为零时返回空输出且不编译。

    Raises:
        TypeError: A/B 不是 E4M3。
        ValueError: 输入格式、对齐（K % 16、N % 8、16 B 行距）或 tile id 不合法。
        RuntimeError: 缺少 CuTe DSL、设备不支持，或在 capture 内首次编译或分配 split-K 计数器。
            须在 capture 外预热所用分档；执行使用调用方的当前 stream，不回退到其他后端。
    """
    _check_inputs(a, b, a_scale, b_scale, out_dtype)
    if tile is not None and tile not in _TILES:
        raise ValueError(f"unknown CuTe FP8 tile id {tile!r}; valid ids: {', '.join(TILE_IDS)}")
    m, k = a.shape
    n = b.shape[0]
    index = a.device.index if a.device.index is not None else torch.cuda.current_device()
    arch, _, _ = _device_info(index)
    if arch < (8, 9):
        raise RuntimeError("CuTe FP8 GEMM requires SM89+ FP8 tensor cores")
    version = version or _default_version(index)
    if version not in _VERSIONS:
        raise ValueError(f"unknown CuTe FP8 GEMM version {version!r}")
    if version == "sm120" and arch[0] != 12:
        raise RuntimeError("CuTe FP8 GEMM version 'sm120' requires an SM120 device")
    if splits is not None and (type(splits) is not int or splits < 1):
        raise ValueError("splits 必须是正整数")
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)  # (M, N)，行主序连续
    if out.numel() == 0:
        return out
    tile, even, splits, k_per, bn = _plan(m, n, k, tile, version, splits, index)
    key = _key(version, tile, out_dtype, even, arch, splits)
    compiled = _COMPILED.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up this CuTe GEMM tile/dtype outside CUDA graph capture before calling it")
        with torch.cuda.device(index):
            compiled = _COMPILED[key] = _compile(tile, out_dtype, even, version, splits)
    tiles_n = -(-n // bn)
    raster = _launch_raster(tile, tiles_n)
    # 调用方在 index 设备上的当前 stream（含 graph capture stream）；raw 接口省掉构造 Stream 对象。
    stream = torch._C._cuda_getCurrentRawStream(index)
    if splits > 1:
        # 每个 split 的 FP32 部分和；列补齐到 BN 的倍数，行只写有效行，所以不需要清零。
        ws = torch.empty((splits, m, tiles_n * bn), dtype=torch.float32, device=a.device)
        cnt = _counters(a.device)
    else:
        ws = cnt = out  # 不切 K 的 kernel 不访问这两个指针，只需满足对齐的合法地址
    compiled(
        a.data_ptr(), b.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(), out.data_ptr(),
        ws.data_ptr(), cnt.data_ptr(),
        m, n, k, a.stride(0), b.stride(0), raster, k_per,
        stream,
    )
    return out

def fp8_gemm_sm80(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    tile: str | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """显式使用 cp.async 实现；输入、输出与预热要求见 fp8_gemm。"""
    return fp8_gemm(a, b, a_scale, b_scale, out_dtype, tile, version="sm80", splits=splits)

def fp8_gemm_sm120(a, b, a_scale, b_scale, out_dtype=None, tile: str | None = None, splits: int | None = None):
    """显式使用 SM120 TMA 实现；输入、输出与预热要求见 fp8_gemm。"""
    return fp8_gemm(a, b, a_scale, b_scale, out_dtype or torch.bfloat16, tile, version="sm120", splits=splits)
