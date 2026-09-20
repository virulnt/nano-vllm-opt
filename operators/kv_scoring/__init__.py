"""可选的 KV 驱逐评分：norm(V) / (norm(K) + eps)。

    原精度 K/V -> 独立评分 kernel --------+
    INT8/FP8   -> store 内融合评分 --------+-> score_sum

普通 store 不接收 score_sum；需要评分时从本包进入。
引擎由 Config.kv_eviction_min_retained_tokens 决定是否分配分数页，默认关闭。
"""
