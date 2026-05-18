# Legacy benchmark results (kvcache_block_size = 256)

这四份报告收集于 `kvcache_block_size` 默认值从 256 改为 16
（`.superpowers/specs/2026-07-28-kvcache-block-size-16-design.md`）之前：

- `baseline.md`（原 `stage1-baseline.md`）——四组基线矩阵（W8A8 × INT8 KV）
- `fused-attention.md`（原 `stage2-fused-attention.md`）——融合 INT8 分页注意力三档对照
- `prefix-cache.md`（原 `stage3-prefix-reuse.md`）——前缀复用 INT8 适配验证
- `paged-eviction.md`（原 `stage4-paged-eviction.md`）——块级 PagedEviction，已被
  [`../../kv-cache/eviction/report.md`](../../kv-cache/eviction/report.md)（block=16 重测）取代

保留仅供历史对照，**不代表当前引擎默认配置下的性能**，README 与简历表述不得引用这里
的数字。`baseline.md`、`fused-attention.md`、`prefix-cache.md` 三份目前还没有 block=16
版本的继任报告——不是被取代，是尚未重跑；重跑后的新报告应落在
`results/system/baseline/`、`results/operators/int8-paged-attention/`、
`results/kv-cache/prefix-cache/`。
