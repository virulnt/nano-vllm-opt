"""CuTe DSL FP8 GEMM 的 Torch 入口、tile 分档与编译缓存。

引擎默认的 W8A8 FP8 GEMM backend（``Config.w8a8_fp8_gemm_backend='cute'``）。tile id 与自动分档移植自
已删除的 CUTLASS 2.x backend 的 ``select_tile_*``，阈值来自它在 RTX 4070 SUPER / RTX PRO 6000 / RTX 5090
上的冷 L2 测量；sm_89 只在 4096 < N <= 8192 的大 M 档偏离（见 ``_select_sm89``）。RTX 5090 上 Qwen3.5-9B
的投影形状改用本实现实测的 (tile, split-K) 表 ``_RTX5090_PLAN``；其余 sm_120 形状与设备的分档未在本实现上实测。
两份实现共用 tile 表与 split-K 入口约定：sm_120 一律走 sm120.py（TMA + warp 特化），其余设备走 sm80.py
（cp.async 多级流水）。

依赖 nvidia-cutlass-dsl==4.6.1；只在非空 CUDA 调用时导入。
"""

from __future__ import annotations

from functools import cache, lru_cache
from importlib import import_module
from typing import Any

import torch

__all__ = ["TILE_IDS", "fp8_gemm", "select_tile", "warmup"]

# (BM, BN, BK, stages, warps_m, warps_n)。CTA tile 与流水级数沿用 CUTLASS 同名档位，warp 排布不同：
# - m16 / m32：CUTLASS 在 K 方向放 2 个 warp（CTA 内 sliced-K），这里的 MMA 排布不切 K，
#   同样的 CTA tile 改在 M/N 方向摆 warp；
# - vllm_*（128x128x64）：CUTLASS 用 4 个 warp（warp tile 64x64），这里用 8 个（64x32）。该档 smem
#   占满一个 SM 只能驻留一个 CTA，4 个 warp 掩盖不了 ldmatrix 与地址计算的延迟（ncu 锁频对比见
#   本地 data/cute-fp8-gemm/）；每线程寄存器也从约 235 降下来，ptxas 不再每个 k-tile 重算地址。
_TILES: dict[str, tuple[int, int, int, int, int, int]] = {
    "m16": (16, 64, 128, 5, 1, 2),
    "m32": (32, 64, 128, 5, 2, 2),
    "wide": (128, 64, 128, 3, 2, 2),
    "vllm_n4k": (128, 128, 64, 5, 2, 4),
    "vllm_big": (128, 128, 64, 5, 2, 4),
    "vllm_n8k": (256, 128, 64, 3, 4, 2),
    "vllm_n4k_streamk": (128, 128, 64, 5, 2, 4),
    # BM=64/96：只由 RTX 5090 分档表选用，补 32 行与 128 行之间的 M 方向粒度。
    "m64n64": (64, 64, 128, 5, 2, 2),
    "m64n128": (64, 128, 128, 4, 2, 2),
    "m64n256": (64, 256, 64, 4, 2, 4),
    "m96n128": (96, 128, 128, 3, 2, 2),
    # sm120（TMA）专用变体：CTA tile 与流水同名档，MMA warp 加倍。TMA 版的 MMA warp 只做 ldmatrix + mma，
    # 4 个 warp 不足以掩盖其依赖延迟；只由 RTX 5090 分档表选用。
    "m16w4": (16, 64, 128, 5, 1, 4),
    # N=1024、16 < M <= 24：缩短每个 split 的流水环，CTA / MMA 排布保持不变。
    "m16w4_p4": (16, 64, 128, 4, 1, 4),
    "m32w8": (32, 64, 128, 5, 2, 4),
    "m64n64w8": (64, 64, 128, 5, 2, 4),
    "m64n128w8": (64, 128, 128, 4, 2, 4),
    "m96n128w8": (96, 128, 128, 3, 2, 4),
    "widew8": (128, 64, 128, 3, 4, 2),
    # sm120 decode 档：TMA 不受 cp.async 每线程搬运量约束，可用 BM=16 配 8 个 MMA warp、宽 BN 配少 warp；
    # BK=64 的档把 smem 压到能放下更宽的 BN。sm80 的线程排布校验会拒绝其中一部分。
    "m16n128": (16, 128, 128, 5, 1, 4),
    "m16n128w8": (16, 128, 128, 5, 1, 8),
    "m32n128": (32, 128, 128, 4, 2, 2),
    "m32n128w8": (32, 128, 128, 4, 2, 4),
    "m64n128k64w8": (64, 128, 64, 4, 2, 4),
    "m16n256": (16, 256, 64, 5, 1, 8),
    "m32n256": (32, 256, 64, 4, 2, 4),
    "m64n256w8": (64, 256, 64, 4, 2, 4),
}
TILE_IDS = tuple(_TILES)

# 对应 CUTLASS 的 GemmIdentityThreadblockSwizzle<1>：blockIdx.x 走 M、blockIdx.y 走 N。
# vllm_n4k_streamk 在 CUTLASS 里只改变 CTA 遍历顺序（不切 K），这里用 M 方向分组光栅化近似。
_RASTER = {"vllm_n4k_streamk": 8}

# 与 CUTLASS 分档同源的阈值，见文件头。
_STREAMK_RASTER_MIN_M = 4096
# 5090 分档表外（M > 2048）的 9B 投影按「wave 数 × BM·BN × 成本系数」选 tile。
# - 不含 256x128（vllm_n8k）：sm120（TMA）实现跑它比 sm80 同 tile 慢 13–29×，MMA warp 加倍到 16 个（4x4 / 8x2、
#   3 或 4 级流水）仍慢 3–4×，sm_120 自动分档不选它。
# - widew8（128x64，8 个 MMA warp）系数由 M ∈ {2112..8192} 的配对扫描拟合：wave 尾部占比高的点它比 128x128
#   更省（如 N=1024 的大 M），整 wave 的点 128x128 仍更优。
_RTX5090_WAVE_COST = (
    ("m32", 32, 64, 1.259),
    ("wide", 128, 64, 0.840),
    ("vllm_big", 128, 128, 0.763),
    ("widew8", 128, 64, 0.800),
)

# RTX 5090（170 SM）上 Qwen3.5-9B 投影的 sm120 分档：(N, K) -> [(max_m, tile, splits), ...]，M 落在第一个
# max_m >= M 的档，覆盖 M <= 2048。断点是 sm120 候选逐测点扫描（与旧纯 sm80 表成对交替比较）的测点：M <= 128 全部形状，
# 另加 N=64 的 M ∈ (432, 2016]；其余 M > 128 沿用此前的断点与 (tile, splits)，原 sm80 档换成同 CTA tile 的
# MMA warp 加倍变体。N=1024 的 M <= 128 与 N=64 的 512 < M <= 1536 另经轮换输入的 CUDA graph 配对复测，
# 合并相邻同配置档；版本仍统一由 _default_version 选择，不按测点混用实现。
# M 超出表尾或形状不在表内时走 _select_rtx5090 的旧分档、不切 K。
_RTX5090_PLAN: dict[tuple[int, int], tuple[tuple[int, str, int], ...]] = {
    (64, 4096): ((48, "m16w4", 8), (56, "m16w4", 6), (88, "m16w4", 8), (96, "m16w4", 6), (160, "m16w4", 8), (208, "m16w4", 6), (256, "m16w4", 8), (416, "m16w4", 6), (432, "m16w4", 4), (448, "m16w4", 6), (512, "m32w8", 8), (1344, "m32w8", 4), (1536, "m32w8", 2), (1800, "m64n64w8", 4), (2016, "m64n64", 4), (2048, "m64n64w8", 2)),
    (1024, 4096): ((12, "m16w4", 6), (16, "m16w4", 4), (24, "m16w4_p4", 6), (32, "m16w4", 4), (48, "m16w4", 2), (64, "m32w8", 4), (160, "m32w8", 2), (320, "m64n64w8", 2), (640, "m64n64w8", 1), (672, "m32w8", 1), (864, "m96n128w8", 2), (1344, "m64n128w8", 1), (2016, "m96n128w8", 1), (2048, "vllm_big", 1)),
    (4096, 4096): ((2, "m16w4", 1), (4, "m32w8", 1), (32, "m16n128w8", 1), (48, "m16n128", 1), (64, "m32n128", 2), (96, "m32n128w8", 1), (104, "m64n64w8", 1), (128, "m64n128w8", 2), (192, "m96n128w8", 2), (320, "m64n128w8", 1), (480, "m96n128w8", 1), (640, "vllm_big", 1), (832, "m64n64w8", 1), (960, "m96n128w8", 1), (1088, "m64n64w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n64w8", 1), (1664, "widew8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (4096, 12288): ((1, "m16n128", 2), (2, "m16n128w8", 2), (4, "m16n128", 2), (8, "m32", 2), (16, "m16w4", 2), (32, "m32", 2), (64, "m64n64w8", 2), (80, "m96n128w8", 3), (128, "m64n128w8", 2), (192, "m96n128w8", 2), (320, "m64n128w8", 1), (480, "m96n128w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 2), (736, "m64n64w8", 1), (768, "widew8", 2), (800, "m64n64w8", 1), (832, "m64n128w8", 2), (960, "m96n128w8", 1), (1056, "m64n64w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 2), (1664, "m64n128w8", 1), (1728, "m96n128w8", 2), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (8192, 4096): ((2, "m16w4", 1), (4, "m16n128w8", 1), (16, "m16w4", 1), (24, "m32", 1), (32, "m32w8", 1), (56, "m32n128w8", 1), (64, "m64n64w8", 1), (128, "m64n128w8", 1), (192, "m96n128w8", 1), (256, "vllm_big", 1), (320, "m64n256", 1), (384, "m64n64w8", 1), (480, "m96n128w8", 1), (512, "m64n64w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (704, "m64n64w8", 1), (832, "m64n128w8", 1), (896, "vllm_big", 1), (960, "m64n256", 1), (1152, "m64n128w8", 1), (1248, "m96n128w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 1), (1664, "vllm_big", 1), (1728, "m96n128w8", 1), (1856, "m64n128w8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "m64n128w8", 1)),
    (12288, 4096): ((16, "m16n128w8", 1), (24, "m32n256", 1), (28, "m32n128w8", 1), (32, "m32n256", 1), (64, "m64n128k64w8", 1), (96, "m96n128w8", 1), (128, "m64n64w8", 1), (192, "m64n256", 1), (256, "m64n64w8", 1), (288, "m96n128w8", 1), (320, "m64n128w8", 1), (384, "vllm_big", 1), (448, "m64n256", 1), (480, "m96n128w8", 1), (512, "m64n128w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (768, "m64n128w8", 1), (896, "vllm_big", 1), (960, "m96n128w8", 1), (1024, "vllm_big", 1), (1088, "m64n256", 1), (1152, "m96n128w8", 1), (1216, "m64n128w8", 1), (1280, "vllm_big", 1), (1344, "m64n256", 1), (1408, "widew8", 1), (1440, "m96n128w8", 1), (1472, "m64n128w8", 1), (1536, "vllm_big", 1), (1632, "m96n128w8", 1), (1664, "widew8", 1), (1792, "vllm_big", 1), (1824, "m96n128w8", 1), (1920, "m64n128w8", 1), (1984, "m64n256", 1), (2048, "m96n128w8", 1)),
    (24576, 4096): ((16, "m16n256", 1), (32, "m32n256", 1), (64, "m64n256w8", 1), (80, "m32n128w8", 1), (96, "m32n128", 1), (128, "m64n64w8", 1), (192, "m64n256", 1), (256, "m64n128w8", 1), (320, "m64n256", 1), (384, "widew8", 1), (448, "m64n256", 1), (480, "m96n128w8", 1), (512, "vllm_big", 1), (576, "m96n128w8", 1), (640, "vllm_big", 1), (672, "m96n128w8", 1), (704, "m64n128w8", 1), (896, "vllm_big", 1), (1024, "m64n128w8", 1), (1056, "m96n128w8", 1), (1088, "m64n256", 1), (1152, "m96n128w8", 1), (1216, "m64n256", 1), (1248, "m96n128w8", 1), (1280, "vllm_big", 1), (1792, "m64n256", 1), (1824, "m96n128w8", 1), (1920, "vllm_big", 1), (1984, "m64n256", 1), (2016, "m96n128w8", 1), (2048, "vllm_big", 1)),
}


def _rtx5090_plan(m: int, n: int, k: int) -> tuple[str, int] | None:
    for max_m, tile, splits in _RTX5090_PLAN.get((n, k), ()):
        if m <= max_m:
            return tile, splits
    return None

# key = (version, tile, out_dtype, even, arch, splits)；两份实现不能复用彼此的编译产物。
_COMPILED: dict[tuple, Any] = {}
_VERSIONS = ("sm80", "sm120")


def _default_version(index: int) -> str:
    """默认入口的实现：sm_120 走 sm120（TMA），其余走 sm80（cp.async）。

    fp8_gemm（引擎入口）与 warmup 都经这里选版本：编译缓存按版本隔离，预热别的版本等于没预热，
    首次 prefill 会在请求路径上现编译。
    """
    return "sm120" if _device_info(index)[0][0] == 12 else "sm80"

# split-K 计数器：每设备一份、初始为零，kernel 内最后到达的 CTA 自行复位。同一设备上不能有两个
# split-K launch 并发执行（引擎的 GEMM 都在同一条 compute stream 上顺序执行）。
_SPLIT_COUNTERS = 1 << 16
_COUNTERS: dict[int, torch.Tensor] = {}


def _select_sm89(m: int, n: int, k: int) -> str:
    # 与 CUTLASS 分档的唯一差异：4096 < N <= 8192 的大 M 不用 256x128（vllm_n8k），改用 128x128 的 2x4 warp
    # 排布（vllm_big）；冷 L2 对照见本地 data/cute-fp8-gemm-sm89-1106/。
    if m <= 64:
        return "m32"
    if m <= 512:
        return "wide"
    if n <= 4096:
        return "vllm_n4k_streamk" if (k >= 8192 and m > _STREAMK_RASTER_MIN_M) else "vllm_n4k"
    return "vllm_big"


def _select_sm120_large(m: int, n: int, k: int) -> str:
    # sm_120 大 M 分档照搬 CUTLASS 的 select_tile_sm120（其大 M 段沿用 sm_89 的 CUTLASS 阈值），未在 sm_120 实测；
    # 唯一差异：4096 < N <= 8192 不用 256x128（vllm_n8k），原因见 _RTX5090_WAVE_COST。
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
    return _select_sm120_large(m, n, k)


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
    index = torch.cuda.current_device() if device is None else torch.device("cuda", device).index
    return _select_tile(m, n, k, index if index is not None else torch.cuda.current_device())


def _select_tile(m: int, n: int, k: int, index: int) -> str:
    capability, name, sm_count = _device_info(index)
    if capability[0] == 12:
        if name == "NVIDIA GeForce RTX 5090":
            return _select_rtx5090(m, n, k, sm_count)
        return _select_sm120(m, n, k)
    return _select_sm89(m, n, k)


def _check_inputs(a, b, a_scale, b_scale, out_dtype) -> None:
    tensors = (a, b, a_scale, b_scale)
    if not all(t.is_cuda for t in tensors):
        raise ValueError("operators.gemm.fp8.cute requires CUDA inputs")
    if not all(t.device == a.device for t in tensors):
        raise ValueError("operators.gemm.fp8.cute requires all inputs on one CUDA device")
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


def _compile(tile: str, out_dtype: torch.dtype, even: bool, version: str, splits: int = 1):
    try:
        import cutlass
        from cutlass import cute
        from cutlass.cute.runtime import make_ptr
    except ImportError as exc:
        raise RuntimeError("CuTe FP8 GEMM requires the optional dependency nvidia-cutlass-dsl==4.6.1") from exc
    implementation = import_module(f".{version}", __package__)
    # 配置统一取自 _TILES，本地 tile 扫描脚本靠往里注入候选。
    cfg = implementation.TileConfig(*_TILES[tile])
    dsl_out = cutlass.BFloat16 if out_dtype == torch.bfloat16 else cutlass.Float16
    if version == "sm80":
        gemm = implementation.Fp8GemmKernel(cfg, dsl_out, even, splits)
    else:
        gemm = implementation.Fp8GemmKernel(cfg, dsl_out, splits)
    gmem = cute.AddressSpace.gmem
    # 地址只用于类型推导；对齐属性写进指针类型，运行时传入的指针必须满足同样的对齐。
    ptrs = [
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),
        make_ptr(dsl_out, 16, gmem, assumed_align=16),
    ]
    ptrs += [make_ptr(cutlass.Float32, 16, gmem, assumed_align=16), make_ptr(cutlass.Int32, 16, gmem, assumed_align=4)]
    ints = [cutlass.Int32(128)] * 5 + [cutlass.Int32(1)] * 2
    # TVM-FFI 调用约定：运行时指针、整数与 stream 都以 Python int 传入，省掉逐参数构造 DSL 对象，
    # 单次 host 提交开销与 C++ extension 同量级。
    return cute.compile(gemm, *ptrs, *ints, _cu_stream(0), options="--enable-tvm-ffi")


def _cu_stream(handle: int):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(handle)


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    tile: str | None = None,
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

    Returns:
        [M, N] 连续 CUDA 张量。输入不修改；M/N 为零时返回空输出且不编译。

    Raises:
        TypeError: A/B 不是 E4M3。
        ValueError: 输入格式、对齐（K % 16、N % 8、16 B 行距）或 tile id 不合法。
        RuntimeError: 缺少 CuTe DSL、设备低于 SM89，或在 CUDA graph capture 内首次编译。
            不回退到其他 backend。每个 (tile, out_dtype, 是否整除) 首次编译须在 capture 外完成，
            之后对任意 M/N/K 复用，并在调用方当前 stream 上执行。
    """
    return _fp8_gemm(a, b, a_scale, b_scale, out_dtype, tile, version=None)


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
    for n, k in sorted(set(shapes)):
        for m in range(1, max_m + 1):
            ver = version or _default_version(index)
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
        _fp8_gemm(a, b, s_a, s_b, out_dtype, None, version=key[0])
        built += 1
    torch.cuda.synchronize(dev)
    return built


def _fp8_gemm(a, b, a_scale, b_scale, out_dtype, tile, *, version, splits=None):
    # version=None 按设备选默认实现（见 _default_version）；两份实现的输入校验、分档、stream 与 capture 契约一致。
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
    raster = _RASTER.get(tile, 1)
    # 调用方在 index 设备上的当前 stream（含 graph capture stream）；raw 接口省掉构造 Stream 对象。
    stream = torch._C._cuda_getCurrentRawStream(index)
    if splits > 1:
        # 每个 split 的 FP32 部分和；列补齐到 BN 的倍数，行只写有效行，所以不需要清零。
        ws = torch.empty((splits, m, -(-n // bn) * bn), dtype=torch.float32, device=a.device)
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
