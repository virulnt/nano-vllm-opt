"""Per-token 量化的后端中立契约，不依赖 kernel 实现。"""

# 对称 INT8 的正半幅。独立量化与 producer-fused 版本都固定到 [-127, 127]。
SYM_MAX = 127.0

__all__ = ["SYM_MAX"]
