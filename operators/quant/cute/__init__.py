"""不改动生产 CUDA backend 的 CuTe 融合算子入口。"""

__all__ = ["final_rmsnorm", "qk_rmsnorm_rope"]


def __getattr__(name):
    if name == "final_rmsnorm":
        from .rmsnorm import final_rmsnorm

        return final_rmsnorm
    if name == "qk_rmsnorm_rope":
        from .qk_norm_rope import qk_rmsnorm_rope

        return qk_rmsnorm_rope
    raise AttributeError(name)
