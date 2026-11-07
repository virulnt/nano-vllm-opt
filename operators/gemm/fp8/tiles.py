"""FP8 GEMM 的 CTA tile 描述与通用候选档。"""

from dataclasses import dataclass

MMA_SHAPE = (16, 8, 32)
COPY_BYTES = 16  # cp.async 与输出写回都用 16 B 向量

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

    @property
    def threads(self) -> int:
        return self.warps_m * self.warps_n * 32

    def smem_bytes(self, out_bytes: int = 2) -> int:
        # 主循环 smem 与 epilogue 暂存复用同一块，取两者较大值。
        return max(self.stages * (self.bm + self.bn) * self.bk, self.bm * self.bn * out_bytes)

    def validate(self) -> None:
        """检查 cp.async 路径约束；TMA 路径在其 kernel 内做独立校验。"""
        mma_m, mma_n, mma_k = MMA_SHAPE
        # B 的 permutation 把 N 方向扩成 16，ldmatrix 才能用 x4。
        if self.bm % (self.warps_m * mma_m) or self.bn % (self.warps_n * mma_n * 2):
            raise ValueError(f"{self}: BM/BN 必须整除 warp 排布 × MMA 形状")
        if self.bk not in (64, 128) or self.bk % mma_k:
            raise ValueError(f"{self}: BK 只支持 64 或 128")
        if self.stages < 3:
            raise ValueError(f"{self}: 流水级数至少为 3")
        chunks_k = self.bk // COPY_BYTES
        if self.threads % chunks_k or self.bm % (self.threads // chunks_k) or self.bn % (self.threads // chunks_k):
            raise ValueError(f"{self}: cp.async 线程排布必须整除 (BM, BK) 与 (BN, BK)")
        chunks_n = self.bn // 8
        if self.threads % chunks_n or self.bm % (self.threads // chunks_n):
            raise ValueError(f"{self}: 输出写回线程排布必须整除 (BM, BN)")
        if self.smem_bytes() > 101376:
            raise ValueError(f"{self}: smem {self.smem_bytes()} B 超过 sm_89/sm_120 单 CTA 上限 101376 B")
