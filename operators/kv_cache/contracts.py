"""KV store backend 共享的数值常量，不依赖任何 kernel 实现。"""

# 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的分母下限。
SCORE_EPS = 1e-6
# per-token-per-head scale 下限；极小向量钳位后 payload 收敛到 0。
KV_SCALE_MIN = 1e-6

__all__ = ["KV_SCALE_MIN", "SCORE_EPS"]
