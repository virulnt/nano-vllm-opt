# 历史结果归档

`results/` 保留已完成实验的历史报告与数字快照。对应的 benchmark、评测、量化导出与原始
运行产物已从仓库移除，因此这些报告**不可由当前工作树重跑**，也不能外推为当前性能、质量
或兼容性结论。

不同报告的硬件、软件版本、KV block size、GPU 占用与样本各不相同；只可在每份报告明确的
边界内阅读，禁止跨报告拼表。

## 保留报告

| Area | 报告 |
|---|---|
| System / Serving | [system/serving/report.md](system/serving/report.md)、[system/serving/attention-backend-cuda.md](system/serving/attention-backend-cuda.md) |
| System / W8A8-FP8 | [system/w8a8-fp8/report.md](system/w8a8-fp8/report.md) |
| System / Speculative | [system/speculative/report.md](system/speculative/report.md) |
| KV Cache / Eviction | [kv-cache/eviction/report.md](kv-cache/eviction/report.md) |
| KV Cache / Quantization | [kv-cache/quant-error/report.md](kv-cache/quant-error/report.md)、[kv-cache/scale-only-contract/report.md](kv-cache/scale-only-contract/report.md) |
| Operators / INT8 paged attention | [operators/int8-paged-attention/decode-native-cuda.md](operators/int8-paged-attention/decode-native-cuda.md)、[operators/int8-paged-attention/tile-search.md](operators/int8-paged-attention/tile-search.md)、[operators/int8-paged-attention/decision-prefill-cuda.md](operators/int8-paged-attention/decision-prefill-cuda.md) |

未列出的实验族不保留可用报告。