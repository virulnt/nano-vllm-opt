"""FP8 GEMM 的 CTA tile 描述与通用候选档。"""

from dataclasses import dataclass

MMA_SHAPE = (16, 8, 32)

# (BM, BN, BK, stages, warps_m, warps_n)。
TILE_CONFIGS = {
    "m16": (16, 64, 128, 5, 1, 2),
    "m32": (32, 64, 128, 5, 2, 2),
    "wide": (128, 64, 128, 3, 2, 2),
    "vllm_n4k": (128, 128, 64, 5, 2, 4),
    "vllm_big": (128, 128, 64, 5, 2, 4),
    "vllm_n8k": (256, 128, 64, 3, 4, 2),
    "vllm_n4k_streamk": (128, 128, 64, 5, 2, 4),
}


@dataclass(frozen=True)
class TileConfig:
    """CTA tile 与 warp 排布；全部是编译期常量。"""

    bm: int
    bn: int
    bk: int
    stages: int
    warps_m: int
    warps_n: int
