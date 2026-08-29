"""PagedEviction 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的可选 KV 能力：分数页契约、独立 oracle 与带分数的 store 入口。

不是 KV storage 本体，默认不启用（引擎侧由 ``Config.kv_eviction_min_retained_tokens`` 决定是否分配分数页）。
`operators.kv` 与 `operators.attention.preprocess` 的主线 store 入口不接受 ``score_sum``；需要分数页时必须走本包：
原精度 K/V 的分数由本包独立 kernel 归约，量化路径（INT8 / FP8 / fused QK）的分数由各自 store kernel 内的
可选融合分支产出，本包只负责校验分数页并把它交给同一个 kernel。
"""
