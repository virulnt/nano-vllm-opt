# Scale-only 对称 INT8/FP8 KV Cache：契约重构结果

> 本报告只汇总当前 scale-only 契约的真实运行。数值事实源是仓库根
> `data/kv-{store,decode,serving,quality}-*.json` 与同名 manifest；所有引用的本轮
> manifest 均为 `official=true`。它们并非同一次运行，表格只在各自明确的组内比较。

## 〇、结论

Qwen3-4B、RTX 4070 SUPER 12GB、eager、原精度权重下，scale-only 对称 INT8 与 FP8
每 token 都是 76,032 B，恰为 FP16 KV 的 51.6%，使本次固定预算中的 KV token 容量从
14,688 提升到 28,496。这个是**存储布局相同**造成的容量结果，不是 INT8/FP8 两者之间的
显存收益。

在本次小并发 serving 格中，8-bit decode 比 FP16 慢：并发 1 为约 40.0 对 49.7 output
 tok/s，并发 4 为 145.0–145.8 对 176.3 output tok/s。因此不把容量翻倍写成单请求吞吐
收益。融合 decode 避免了独立反量化基线的 256 MiB 临时张量；但是否快于 FP16 仍随
batch/context/payload 而变。

质量矩阵以 FP16 KV 为可复现基线：INT8 / FP8 的 cache-aware logits top-1 一致率为
98.73% / 99.31%；GSM8K 5-shot、300 样本为 87.00% / 84.67%，FP16 为 86.67%。needle
在 2K/4K/8K 的全部成功 cell 均为 1.0；16K 的三档和 32K 的 FP16 格实际为
`AssertionError()`，被旧 probe 错标成 OOM；32K 的 INT8/FP8 格才记录到 CUDA OOM。
因此 8K 以上没有可审计的 needle 质量结论，须以修复后的 probe 重跑。旧非对称 uint8
质量对照按用户确认未在本轮补跑，不能把这些数解释为新的非对称对照结论。

## 一、Setup

| 项 | 口径 |
| --- | --- |
| GPU / driver | RTX 4070 SUPER 12GB / 610.57.04 |
| CUDA / Torch / Triton | 12.8 / 2.10.0+cu128 / 3.6.0 |
| 模型 | `~/huggingface/Qwen3-4B` 原精度权重 |
| 执行 | eager、TP=1、Triton attention、`kvcache_block_size=16` |
| KV 档 | `fp16`、`int8_per_token_head`、`fp8_per_token_head` |
| 8-bit 布局 | signed INT8 或 FP8 E4M3FN payload，逐 token/逐 KV-head FP32 scale，无 zero point |

新鲜 prefill 有意写入原精度 KV；本报告中的 8-bit 回读证据仅覆盖 decode、cache-aware
chunked logits 与 needle 生成，不能外推为 fresh prefill 已量化。

## 二、存储与 serving

固定 `prompt=512`、`output=128`、并发 {1,4}、1 warmup / 3 repeats，三格只换
`kvcache_dtype`。三次重复只足以说明量级和方向，不能支持细百分点排序。

| KV 档 | KV B/token | KV blocks | KV token 容量 | output tok/s（并发 1 / 4） | TPOT mean（并发 1 / 4） |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 147,456 | 918 | 14,688 | 49.72 / 176.34 | 19.80 / 21.08 ms |
| 对称 INT8 | 76,032 | 1,781 | 28,496 | 40.10 / 144.97 | 24.66 / 26.02 ms |
| FP8 E4M3FN | 76,032 | 1,781 | 28,496 | 39.99 / 145.75 | 24.73 / 25.87 ms |

8-bit payload 从 2 B 降到 1 B，但逐 token/逐 KV-head 的 FP32 scale sidecar 也计入上表，
所以实测占 FP16 的 51.6% 而非恰好 50%。两档 8-bit 都保留同样的 scale sidecar，故二者
逐字节等大。该实验的并发上限仅为 4，未测容量压力下 scheduler 吞吐如何随 FP8/INT8 改变。

## 三、算子归因

写入微基准覆盖 tokens {1,8,32,128,512,2048}、`score_sum` 开/关、200 samples。FP8
只允许 Triton；INT8 额外跑 CUDA，FP8 请求 CUDA 会显式报错。Qwen3-4B shape、2048 token
的 p50 如下：

| payload / `score_sum` | Triton p50 | CUDA p50 |
| --- | ---: | ---: |
| INT8 / off | 0.0481 ms | 0.0410 ms |
| INT8 / on | 0.0724 ms | 0.0583 ms |
| FP8 / off | 0.0478 ms | 不适用（显式拒绝） |
| FP8 / on | 0.0716 ms | 不适用（显式拒绝） |

decode 三档包括 FP16 KV、完整物化后的 FP16 临时张量和 fused kernel。batch=8、context=8K
的结果：物化基线约 1.55 ms 且峰值 256.1 MiB；FP16 为 0.626–0.682 ms；融合 INT8 为
0.620 ms、融合 FP8 为 0.531 ms，二者峰值均为 0.0625 MiB。这个单格说明融合避免物化，
不表示任意 shape 都快于 FP16。

## 四、质量与正确性

质量运行使用 Wikitext-2 test 的 4 × 256 token，128-token cache-aware chunk；GSM8K
为 lm-eval 5-shot、limit=300；needle 为 5 samples × depths {0.1, 0.5, 0.9}。

| 相对 FP16 KV | mean KL | P95 KL | top-1 一致率 | GSM8K | Δ GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对称 INT8 | 0.00432 | 0.00813 | 98.73% | 87.00% | +0.33 pt |
| FP8 E4M3FN | 0.00160 | 0.00684 | 99.31% | 84.67% | -2.00 pt |

GSM8K 是 300 样本抽样，不是完整社区 benchmark；单次抽样的 +0.33 / -2.00 pt 不能用来
排序精度档。needle 2K、4K、8K 的 3 depths × 5 samples 在三档均全中。原始 JSON 中
16K 的三档和 32K 的 FP16 是 `oom:AssertionError()`，这不是 OOM 证据；32K 的 INT8/FP8
才是实际 CUDA OOM。修复前的 probe 宽泛捕获了 `AssertionError`/`RuntimeError`，故这些
错误格不支持容量或质量结论，保留原始 JSON 以供审计并等待重跑。

数值正确性方面，INT8 写入 payload 与 FP32 scale 和 PyTorch oracle 逐位一致；FP8 按
反量化容差、最大 1 ULP 与不一致比例三重断言。分页 prefill、decode 和 split-K decode
均通过独立 PyTorch 反量化参考对拍。旧非对称 uint8 仅保留在
`benchmarks/kv_quant_error.py` 作为冻结误差基线，不属于执行路径。

## 五、限制

1. 质量基线是 FP16 KV；旧非对称 uint8 的端到端质量未在本轮重跑。
2. serving 只覆盖 eager、原精度权重、小并发与短 prompt/output，不覆盖 CUDA graph、W8A8
   或容量压力下的 FP8/INT8 调度收益。
3. needle 是单一 passkey 任务，不覆盖 LongBench、多针检索、位置大于 8K 的成功质量格。
4. FP8 在本轮有 GSM8K 负差，但既未做完整 GSM8K，也未建立统计显著性；不得据此声称
   FP8 普遍更差。

## 六、复现

```bash
# 写入：INT8 可选 triton,cuda；FP8 仅 triton。
uv run python operators/kv_cache/benchmark.py --backends triton,cuda --payload-dtype int8 \
  --warmup 20 --repeat 200 --output data/kv-store-symmetric-int8-score-off.json
uv run python operators/kv_cache/benchmark.py --backends triton --payload-dtype fp8_e4m3fn \
  --score-sum --warmup 20 --repeat 200 --output data/kv-store-fp8-e4m3fn-score-on.json

# decode 三档与 serving 矩阵。
uv run python -m benchmarks.kv_decode_kernel_bench --payload-dtype int8 \
  --contexts 2048,8192 --batches 1,8 --json data/kv-decode-symmetric-int8.json
uv run python -m benchmarks.bench_serving --model ~/huggingface/Qwen3-4B --quantization none \
  --kvcache-dtype fp8_per_token_head --concurrency 1,4 --prompt-tokens 512 --output-tokens 128 \
  --warmup-runs 1 --repeats 3 --seed 0 --enforce-eager 1 \
  --json data/kv-serving-qwen3-4b-fp8-e4m3fn.json

# 质量矩阵。
uv run --extra eval python -m benchmarks.kv_quality_matrix --model ~/huggingface/Qwen3-4B \
  --output data/kv-quality-qwen3-4b-regression.json --profile regression
```

## 七、Artifacts

- `data/kv-store-{symmetric-int8,fp8-e4m3fn}-score-{off,on}.json` 与 manifests
- `data/kv-decode-{symmetric-int8,fp8-e4m3fn}.json` 与 manifests
- `data/kv-serving-qwen3-4b-{fp16,int8,fp8-e4m3fn}.json` 与 manifests
- `data/kv-quality-qwen3-4b-{smoke,regression}.json` 与 manifests
- `benchmarks/kv_quality_matrix.py` 与 `tests/evals/test_kv_quality_matrix.py`
