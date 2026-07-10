"""共享 `Scheduler` 测试配置 helper。

`Scheduler.__init__` 直接读取 `myvllm.config.Config` 的字段，不在类内部重复各字段的
默认值——Config 是执行路径唯一的默认值事实源。测试构造轻量 `SimpleNamespace` 而不是
真实 `Config`（真实 `Config` 要加载 HF 模型 config，测试不该付出这个代价），但因此必须
显式提供 Scheduler 会读到的每一个字段。这里集中维护这份字段与默认值，与
`myvllm/config.py` 的对应默认值保持一致，取代此前散落在各测试文件里的重复默认值。

改 `Config` 某字段默认值时，同步改这里；两处漂移是这个 helper 存在的唯一理由。
"""

from types import SimpleNamespace

# 与 myvllm.config.Config 对应字段的默认值一一对应。
_DEFAULTS: dict[str, object] = {
    "max_num_seqs": 8,
    "max_num_batched_tokens": 1024,
    "eos": -1,
    "kvcache_block_size": 256,
    "num_kvcache_blocks": 64,
    "enable_prefix_cache": True,
    "hf_config": None,
    "prefix_cache_eviction_policy": "arc",
    "preemption_recovery": "recompute",
    "hybrid_swap_overflow": "recompute",
    "speculative": False,
    "speculative_method": "ngram",
    "num_speculative_tokens": 4,
    "ngram_max": 3,
    "ngram_min": 2,
    "ngram_corpus_max_entries": 65536,
    "kv_eviction_min_retained_tokens": None,
    "kv_eviction_high_watermark": 0.95,
    "kv_eviction_low_watermark": 0.90,
    "kv_eviction_preemption_window": 32,
    "kv_eviction_preemption_threshold": 2,
    "hybrid_state_host_bytes": 0,
    "hybrid_state_host_lookup": True,
    "hybrid_state_host_sync_restore": False,
}


def make_scheduler_config(**overrides: object) -> SimpleNamespace:
    """返回覆盖 `Scheduler` 会读取的全部字段的测试配置。

    只需传入偏离默认值的字段；GDN 相关字段（`hybrid_state_cache_slots`、
    `hybrid_state_cache_interval` 等）不在默认表里——它们只在 `hf_config` 声明
    linear-attention 层时才被 Scheduler 读到，须与该 `hf_config` 一起显式传入。
    未在默认表里的额外字段（如 `hybrid_state_host_staging_slots`）也可以直接传入，
    原样透传给 `SimpleNamespace`。
    """
    return SimpleNamespace(**{**_DEFAULTS, **overrides})
