# 实测明细

本文保留 Qwen3.5-9B / RTX 5090 的测量条件与记录结果。运行入口见下节；[README](../README.md#性能) 为结果摘要，[指标口径](#指标口径) 定义统计方法。各表只代表对应版本、配置与负载，不代表当前代码已重新测量。

## 新简历：MTP-on / 5090 标定入口

在下节 `benchmark.resume prepare` 命令中额外传 `--mtp-model /path/to/Qwen3.5-9B-MTP`，使用新的输入与结果目录。生成器将 `benchmark/resume-mtp-9b.json` 的参数应用到原负载：全部 8 个引擎格开启 MTP k=4、Draft Graph、FP8 Draft Head、FP8 KV 和 BF16 GDN 活动态，并显式固定 `gdn_decode_core_backend=cuda` 和 `gdn_verify_core_backend=cute`。历史实测批次不与此配方混用。容量两臂均使用 FP8 KV，分别加载 BF16/W8A8 目标权重；Mooncake 比较 8 槽下的 CPU 0/32 GiB；rollout 仍是 256 请求的四臂。16/32/32 分别是容量、前缀、rollout 的候选并发上限，不是实测最优值。先在相同资源约束下检验可启动、能 drain、有 CPU 恢复/基线抢占，再冻结完整矩阵；失败或无抢占不出收益结论。

MTP 算子另跑 `python -m benchmark.mtp_fp8_draft_head_bench --out NEW_HEAD.json` 和 `python -m benchmark.gdn_mma_verify_bench --out NEW_VERIFY.json`。前者是合成 FP8 draft head 形状；后者在等长的 5 位置 verify 中对照 FlashInfer BF16、CUDA gated 与 `cute` 对应的 CuTe SIMT + 独立 gated RMSNorm。命令保留原名，但不再测量实验性的 CuTe MMA 对照臂。各路径保留每位置 BF16 checkpoint，不提交到活动态；raw 与含 gated RMSNorm 分开比较，FlashInfer 的输入布局转换不计入算子计时。混合长度格不提供 FlashInfer 对照。这些结果不等于真实请求的 MTP 加速比，不把下节旧 single-token GDN 或 tensorwise GEMM 结果附到新版批次。

## 简历指标复现入口

`benchmark/resume-9b.json` 保存简历实验的负载条件，与 README 历史批次分开。所有数字都从本次测量生成，不把简历里的目标数字写成断言或预填结果。

| 指标 | 测量入口 | 统计口径 |
| --- | --- | --- |
| FP8 GEMM 的 Decode / Prefill 加速比 | `benchmark.gemm_tensorwise_bench` | 各 21 个形状，5 轮成对测量、完整遍历 3 次；逐形状成对加速比取中位数，再对场景求无权几何平均 |
| 权重 GiB、KV 容量与 GDN 活动池字节 | 容量 worker，复用 `benchmark.experiments` | 从实际模型参数与分配池读取，不将整个 CUDA allocator 占用算成权重 |
| GDN decode core：CUDA FP32 与 FlashInfer BF16 / FP32 | `benchmark.gdn_decode_core_bench` | B=1/8/16/32/64，24 层独立状态池，冷 L2、CUDA Graph，默认 40 个 CUDA Event 样本取中位数 |
| Mooncake TTFT p50 / p95 | `table2` 的 `slots8` | 前 120 s、24 s 预热、到达拉伸 5 倍；8 槽 GPU 快照，对照无 CPU 层 / 32 GiB CPU 层 |
| rollout 被抢占集合累计停顿、重算 token | `table3_pressure` 与 `benchmark.rollout_metrics` | 16 题 × 16 条、上限 8,192；四臂统一请求集合与冻结输出长度，含 drain 全生命周期 |

需要 RTX 5090 32 GB、CUDA 12.8、仓库锁定的依赖与 Qwen3.5-9B 两份模型目录。CPU 内存需容纳模型、32 GiB 前缀快照层或 24 GiB swap 层及运行余量，不得因内存不足偷偷缩小预算。先按 README 准备 BF16 / FP8 模型并设置 `BF16_MODEL`、`FP8_MODEL`，再执行：

```bash
# 只生成输入与本机配置；不下载模型，不运行 GPU 测量。
# pyarrow 只在 DAPO parquet 读取阶段使用，不是引擎依赖。
uv run --with pyarrow python -m benchmark.resume prepare \
  --bf16-model "$BF16_MODEL" --fp8-model "$FP8_MODEL" \
  --out data/resume-inputs

# 容量、前缀缓存与 rollout，共 9 格；续跑加 --resume。
uv run python -m benchmark.experiments pilot \
  --config data/resume-inputs/resume-9b-local.json --out data/resume-run

# 两套微基准不需要模型权重，但明确要求 RTX 5090。
uv run python -m benchmark.gemm_tensorwise_bench data/resume-gemm
uv run python -m benchmark.gdn_decode_core_bench --out data/resume-gdn.json

# 仅读取结果，不重新运行 GPU；可省略 --gemm / --gdn，单独汇总引擎实验。
uv run python -m benchmark.resume render --batch data/resume-run \
  --gemm data/resume-gemm/summary.json --gdn data/resume-gdn.json
```

输出为 `data/resume-run/resume-summary.json` 与 `resume-tables.md`；微基准同时保留配置、manifest、逐轮或逐样本耗时。失败与缺格不能被丢弃后继续出表。输入与微基准输出拒绝覆盖已有路径；实验续跑要求配置指纹不变。准备阶段也支持 `--parquet /path/to/dapo-math-17k.parquet --offline`，此时要求本机已有 SHA256 匹配的 DAPO 与 Mooncake 文件。

**固定输入**：DAPO revision 为 `65877096c24ffa7abc4e4fa5edb95cf3413a5674`，parquet SHA256 为 `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`。recipe 保存原 16 道题的 ID 顺序及 256 条自然输出长度（241 条到上限、15 条 EOS），而不是每次重新采样长度。准备阶段重新分词并核对 token 指纹；tokenizer 或 chat template 漂移时拒绝沿用旧长度，再以本机 workload 的实际文件 SHA256 绑定长度文件。题目文本、权重与原始测量产物仍不入库。

**rollout 对照**：`max_num_seqs=192`、每步预算 2,048 token、KV 自然容量、前缀缓存关闭，swap CPU 预算 24 GiB；组间平均间隔 `16.137233859079306 s`，到达 seed `20261020`。工作点沿用只由重算 + 水位标定的历史配置，不根据本次优化臂结果重新挑点。汇总先固定四臂任一臂被抢占的请求 ID 并集，然后各臂对同一集合累计 `max(相邻 token 交付间隔 - 1 s, 0)`。这是请求可见停顿，包含调度干扰，不等于纯抢占或 PCIe 开销；换出退回重算、请求未完成、ID / 到达 / 输出长度不一致时拒绝报告收益。

**微基准范围**：GEMM 对照使用相同 FP8 E4M3 输入与 scalar scale，BF16 输出；CuTe 仍经真实 per-token/per-channel 生产入口，但本实验将 scale 展开为常量，不代表非均匀 scale 的全部生产性能。baseline 为 `torch._scaled_mm(..., use_fast_accum=False)` 的默认算法，不做额外算法搜索；使用 cuBLASLt 名称前须核对结果内保留的完整 `kernel_names`。计时采用 CUPTI 的全部 GPU activity 总时长，不含 host launch 开销；权重和激活做有限轮换，不声称所有形状都是冷 L2。GDN 每样本前刷写 256 MiB，24 层图的事件时间除以 24；状态持续原地更新，不在样本间复位，与历史测量一致。FP32 FlashInfer 对照为 K-major batch state，不含池 gather/scatter；BF16 为 V-major 索引池。只测递归 core，不包含卷积、Gated RMSNorm 或激活量化；FP8 状态收益不能表述成同精度算法加速。

**历史数字与重测边界**：简历的 Mooncake `4.49 → 3.33 s` 与 rollout 约 `26% / 26.5 万 token` 来自 2026-11-07 的独立批次，不是 README 的 `4.40 → 3.42 s`、`27% / 249,576 token`。GDN 的 `43.69 → 12.93 µs` 是 FP32 对照与 FP8 状态路径的历史 core 微基准，其原实验 revision 与完整 manifest 未恢复，不能承诺逐位复现。两套 9B 引擎配方现在使用 BF16 GDN 活动态和已启用的 BF16 前缀快照，与历史 FP8 批次的状态精度不同。当前源码、编译器、量化产物或 GPU 时钟变化都可能改变重测值；本入口不加载历史终端数字冒充本次测量，也不覆盖 README 冻结实测。

## 9B / RTX 5090 实测记录

RTX 5090 32 GB（sm_120），CUDA 12.8，PyTorch 2.10，Qwen3.5-9B。以下表格为记录批次的实测，不代表当前执行栈的重新测量。除单独注明的状态精度对照外，本节测量使用 FP8 GDN 活动递归状态与快照。

### 量化

容量、TPOT 与 PPL 的测试条件分别列在表后。

| 权重 / KV | 权重显存 | KV 容量（token） | TPOT C=1 | TPOT C=8 | C=8 / BF16 | KV 容量 / BF16 | WikiText-2 PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 16.68 GiB | 324,352 | 11.989 ms | 14.101 ms | 1.000× | 1.00× | 7.123 |
| FP8 / BF16 | 10.23 GiB | 536,832 | 7.402 ms | 7.745 ms | 0.549× | 1.66× | 7.021 |
| FP8 / FP8 | 10.23 GiB | 1,049,312 | 7.456 ms | 7.699 ms | 0.546× | 3.24× | 7.026 |

| 测量项 | 实验参数 |
| --- | --- |
| 容量 | 显存比例 0.9，`max_model_len=32,768`，最大并发 64，每步 token 预算 2,048；KV 自动分配 |
| TPOT | 合成 1,024 输入 + 256 输出，C=1 / 8，显存比例 0.85，生产融合栈，CUDA Graph |
| PPL | WikiText-2 test 完整语料（每配置计分 297,192 token），context 2,048 / stride 512 / cache chunk 256，前缀缓存关闭，eager，生产融合栈 |

- FP8 权重的显存只比 BF16 少 39%：embedding 与 lm_head 保持 BF16，在 9B 里占比不小（按形状估算两者合计约 3.8 GiB，未从产物逐张核实）。
- **PPL**：BF16 / BF16 为 7.123；FP8 / BF16 为 7.021，FP8 / FP8 为 7.026，两档 FP8 都比 BF16 低约 1.4%。BF16 值已用 HF transformers 参考实现核对：同一批前 16,384 token 窗口上 HF 为 6.138、本引擎为 6.144（相差 0.09%），权重 sha256 与 ModelScope 官方一致、两份 tokenizer 切词相同，因此不是 BF16 路径的数值问题；FP8 更低只是该模型在此协议下的现象，不据此宣称量化提高质量，也不外推到其他任务。

### GDN decode core 与 FlashInfer

同为 FP32 递归状态时，自研 CUDA core 与 FlashInfer 在 B=16–64 基本持平；B=1 时 FlashInfer 更快。自研 FP8 状态路径在较大 batch 下的耗时优势伴随状态字节量减少，不能归因为同精度算法加速，也不是模型级 TPOT 收益。

RTX 5090，Qwen3.5-9B 几何（Q/K heads=16、value heads=32、K=V=128），24 层独立状态池，冷 L2，CUDA Graph。只比较递归 core，包含 Q/K L2 norm 与递归门控，不含卷积、Gated RMSNorm 与输出激活量化。单位 µs/层，中位数：

| Batch | 自研 CUDA：FP8 state | FlashInfer：BF16 state pool | 自研 CUDA：FP32 state | FlashInfer：FP32 state |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4.52 | 3.24 | 6.23 | 5.21 |
| 8 | 8.02 | 11.01 | 20.91 | 22.56 |
| 16 | 12.93 | 21.85 | 43.77 | 43.69 |
| 32 | 22.61 | 45.74 | 88.23 | 90.32 |
| 64 | 47.27 | 91.69 | 177.88 | 179.63 |

FlashInfer 版本为 0.7.3。FP32 对照为 `gated_delta_rule_decode` 的 K-major batch state，计时不含状态池 gather/scatter；BF16 对照为 `gated_delta_rule_decode_pretranspose` 的 V-major 索引状态池。Q/K/V 输入均为 BF16，表中的 FP32 / FP8 指递归状态格式，不是输入精度。

当前 `benchmark.gdn_decode_core_bench` 只运行其余三臂，不再运行历史 `ours_fp8`。`benchmark.resume render` 仍可读取含完整 manifest 与四臂样本的历史结果。上表对应的原始 manifest 与 revision 未恢复，仅保留记录批次的中位数；新运行会保留逐样本值和 manifest。

### 混合前缀缓存：部署预算

Mooncake Tool&Agent 前 300 s（1,788 条，前 60 s 预热、后 240 s 计入 1,475 条），到达间隔拉伸 5 倍，输入不截断（最长 121,924 token，`max_model_len=133,120`），最大并发 128；GPU 快照 295 槽（4 GiB）、CPU 层 32 GiB、换出预算 8 GiB；KV 取各臂自然容量（快照池与 staging 的显存计入比较）。三臂 1,788 条全部完成，无超时。

| 配置 | 自然 KV（块） | 每请求实际预填充 | TTFT p50 | TTFT p95 | 捕获率 | GDN 快照缺失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无前缀缓存 | 60,480 | 9,417 | 7.43 s | 26.12 s | 0% | — |
| 仅 GPU 快照 | 44,348 | 6,456 | 3.28 s | 14.75 s | 67.5% | 0.0% |
| GPU + CPU 快照 | 43,687 | 6,455 | 3.33 s | 14.77 s | 67.6% | 0.0% |

- 4 GiB GPU 快照池在这个负载上几乎不淘汰快照，CPU 层只命中 3 次；剩下约 32% 未捕获的复用不是快照缺失造成的。
- 拉伸 3 倍的负载下，无前缀缓存配置出现队列发散和超时，因此使用拉伸 5 倍的工作点。`max_model_len=133,120` 时，默认 2 GiB 换出预算放不下一份满长快照，需显式增大。

### 混合前缀缓存：两级快照验证

同一负载取前 120 s（643 条，预热 24 s，测量 517 条），拉伸 5 倍、不截断、最大并发 128、自然 KV、CPU 层 32 GiB，只改 GPU 快照槽数。8 槽与 73 槽按同一协议测量；「无前缀缓存」为同协议、同型号 RTX 5090 的补测。所有请求均完成，无抢占。8 槽是预算曲线低端，用来验证机制；73 槽仍是 `Config` 的默认槽数，但表中的字节预算是 FP8 快照口径。

| GPU 快照 | CPU 层 | 自然 KV（块） | GDN 快照缺失 | 捕获率 | 每请求实际预填充 | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | CPU 命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无前缀缓存 | — | 60,480 | — | 0% | 10,099 | 5.78 s | 17.65 s | 20.66 s | 82.7 ms | — |
| 8 槽（0.11 GiB） | 无 | 60,055 | 38.2% | 42.8% | 8,530 | 4.40 s | 15.55 s | 18.77 s | 60.7 ms | — |
| 8 槽（0.11 GiB） | 32 GiB | 59,393 | 0.0% | 81.0% | 7,133 | 3.42 s | 13.78 s | 17.68 s | 46.1 ms | 275 |
| 73 槽（1 GiB） | 无 | 56,487 | 3.3% | 77.7% | 7,253 | 3.46 s | 13.73 s | 18.11 s | 46.6 ms | — |
| 73 槽（1 GiB） | 32 GiB | 55,825 | 0.0% | 81.0% | 7,133 | 3.40 s | 13.75 s | 17.66 s | 45.8 ms | 19 |

- 开 CPU 层后，8 槽与 73 槽的每请求预填充均为 7,133，TTFT p50 均约 3.4 s；本窗口内未再因 GDN 快照缺失而重算。不开 CPU 层时，8 槽需要预填充 8,530 token，TTFT p50 为 4.40 s。这个结果不保证其他负载也不受 GPU 快照预算影响。
- 8 槽下 TPOT p50 降低约 24%，TTFT p99 只降约 6%。减少预填充可以减少它与 decode 的计算竞争，但这里没有单独测量各项延迟的来源。
- 两档实测与离线回放的预测一致：8 槽预测 8,483 → 7,152、267 条 CPU 恢复，73 槽预测 7,246 → 7,157、20 条。

### 混合前缀缓存：离线预算曲线

离线回放使用真实调度器和 KV / GDN 目录，但用模拟前向代替模型计算，因此只估算预填充 token 数，不测延迟。回放 trace 前 30 min（前 10 min 预热，测量 7,883 条），拉伸 5 倍、不截断、最大并发 128。KV 容量由 295 槽实测结果外推：每块 266,240 B，每个快照槽约占 54.6 块，CPU 层配置另占约 661 块。

| GPU 快照 | 仅 GPU | GPU + CPU 32 GiB | CPU 层减少 | CPU 恢复请求 |
| --- | ---: | ---: | ---: | ---: |
| 295 槽（4 GiB） | 5,721 | 5,716 | 0.1% | 47 |
| 73 槽（1 GiB） | 5,760 | 5,674 | 1.5% | 162 |
| 32 槽（0.45 GiB） | 6,031 | 5,668 | 6.0% | 810 |
| 8 槽（0.11 GiB） | 6,986 | 5,668 | 18.9% | 3,803 |

- 有 CPU 层时预填充在 8–295 槽之间基本不变；没有 CPU 层时 8 槽比 295 槽多 22%。
- 73 槽比 295 槽多约 27% 的 KV 容量，但 KV 可复用深度只多约 2%；这次离线回放中，继续增加 KV 容量对前缀复用帮助不大。
- 8 槽在 30 min 内写入 CPU 约 186 GiB、恢复 5,530 次，32 槽恢复 1,242 次；`Config` 默认取 73 槽，以较少的 CPU 恢复换约 3 GiB 显存。
- 300 s 冷启动分窗扫描中，2 GiB / 1 GiB 两档按每槽约 330 块外推 KV，高估约 2 倍，这两档的 CPU 层机会偏高，不作为证据；4 GiB 档可用。

## 指标口径

- **TTFT**：请求到达到首个输出 token 的时间。
- **稳态 TPOT**：所有序列输出首 token 后，解码阶段 token 间隔的均值。
- **请求级 TPOT**：单请求首末输出 token 之间的平均间隔。
- **输出间隔 p99**：测量窗口全部逐 token 间隔的 p99；保留尾部信息，但不代表最大停顿。抢占恢复表再对各 seed 的 p99 取中位数。
- **请求完成时延**：请求到达到最后一个输出 token 的时间。
- **成对降幅**：每组计算 `(基线 - 优化) / 基线 * 100%`，再取组间中位数，不是把两个中位数相除。基线与优化必须有相同的配对组，缺组则汇总报错。
- **超时与未完成**：单独计数；不能把已完成请求的延迟分位数当成全部请求的结果。
