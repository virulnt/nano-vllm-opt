"""分页 KV 写入；首次发射时编译，不在 capture 中首次编译。"""

KV_SCALE_MIN = 1e-6


def store_fp16(key, value, slot_mapping, k_cache, v_cache):
    from .store import scatter

    scatter(key, value, slot_mapping, k_cache, v_cache)


def store_fp8(key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales):
    from .store import scatter

    scatter(key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales)
