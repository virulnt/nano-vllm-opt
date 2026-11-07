# Qwen3.5-9B 在 RTX 5090 上的测试记录

以下为 2026 年 11 月各实验的冻结测量，路径相对于测试机的实验归档目录。[运行命令](../README.md#性能配置与复现)

## FP8 GEMM 与量化

11 月 13 日，CuTe 与 cuBLASLt 默认算法使用相同的 E4M3 输入、标量 scale 和 BF16 输出。Decode、prefill 各测 21 个形状，几何平均加速比分别为 **1.19 倍、1.08 倍**。Prefill 有 16 个形状更快，最大回退为 4.19%。

GEMM 记录在 `nvo-dispatch-regression-20261113/results/benchmark/summary.json`。当前容量测量复用实验三的 `no_cache` 配置，在相同的 MTP、CuTe verify、FP8 KV、32 并发和 133,120 最大序列长度下，分别初始化 BF16 与 W8A8 主模型，记录实际分配。每个 KV 块容纳 16 个 token。

| 主模型 | 主模型参数 | 实际 KV 块 | 可分配 KV token |
| --- | ---: | ---: | ---: |
| BF16 | 16.68 GiB | 17,559 | 280,944 |
| W8A8 | 10.23 GiB | 40,836 | 653,376 |

11 月 24 日（测试机 UTC+8）在版本 `b203c6e` 测量，结果见 `nvo-exp13-cute.Igms25IC/{bf16,fp8}.json` 及同名 manifest。容量组只初始化引擎，未提供采样 seed 和数据集指纹，manifest 因此标记为 `official: false`。

<details>
<summary>11 月 21 日 · CUDA verify、16 并发的权重与 KV 容量</summary>

11 月 21 日测量主模型权重与 KV 容量（`bd296c8`）。两组均开启 MTP，使用 CUDA verify、FP8 draft head、FP8 KV 和 BF16 GDN。显存比例 0.9，并发上限 16，最大序列长度 32,768，每个 KV 块容纳 16 个 token。

| 主模型 | 主模型参数 | KV 块数 | KV 容量（token） |
| --- | ---: | ---: | ---: |
| BF16 | 16.68 GiB | 24,882 | 398,112 |
| W8A8 | 10.23 GiB | 48,159 | 770,544 |

容量记录在 `resume-mtp-5090-1121a/out/capacity/pilot/tableA_capacity/`。

</details>

## GDN 解码与 MTP 验证

**MTP 验证。** B=1，4 个候选、5 个位置。从投影后的 QKV 计时到门控输出，含卷积和递归状态检查点。每个 seed 取 Graph replay 中位数，最后一列再取三者中位数。此批融合验证仅测 B=1。

| 单层耗时（µs） | seed 17 | seed 18 | seed 19 | 中位数 |
| --- | ---: | ---: | ---: | ---: |
| FlashInfer 分步 | 8.21 | 8.22 | 8.22 | 8.22 |
| CUDA 卷积 + CuTe 递归与归一化 | 7.92 | 7.94 | 7.99 | 7.94 |
| CuTe 融合卷积、递归与归一化 | 7.25 | 7.27 | 7.27 | 7.27 |

原始数据在 `conv5.moh7/strided{1,2,3}.json`。

<details>
<summary>普通单 token GDN 解码对照</summary>

**单 token 解码。** 使用第 0 层的模型权重，从已投影的 QKVZ、BA 计时到 `out_proj` 输出。两种主模型都用 BF16 递归状态，表中 CUDA / CuTe 指 GDN 解码后端。每轮 CUDA Graph 回放遍历 128 个打乱的请求槽，计时外重置状态。固定 seed 43，每次测 21 轮，取三次运行中位数的中位数。

| Batch | BF16 主模型，CUDA | BF16 主模型，CuTe | W8A8 主模型，CUDA | W8A8 主模型，CuTe |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.70 µs | 30.26 µs | 15.46 µs | 16.01 µs |
| 4 | 24.96 µs | 27.01 µs | 20.67 µs | 22.72 µs |
| 16 | 42.24 µs | 43.26 µs | 32.26 µs | 32.26 µs |

记录在 `gdn-t1.zTdn/confirm{1,2,3}.json`，manifest 缺 Git revision。

</details>

## 混合前缀缓存

11 月 24 日（测试机 UTC+8），版本 `b203c6e`。五组的输入指纹一致，manifest 与运行日志均确认 CuTe verify。逐请求到达、交付时间和计数见 `nvo-exp13-cute.Igms25IC/prefix/`，汇总在同目录的 `comparison.json`。

单张 RTX 5090，W8A8 主模型、FP8 draft head、CuTe GDN verify。五组各运行一次，回放同一段 120 s Mooncake Tool&Agent trace。输入 token 按 trace 的 hash 链确定性合成，保留共享前缀关系，到达间隔拉长 5 倍。启用缓存的四组使用 `in_kernel` 快照物化，无缓存组的该配置解析为 `step_end`。每组完成 643 条请求。按计划到达时间排除 trace 前 24 s 后，517 条计入 TTFT。

| GPU 前缀快照 | CPU 快照缓存 | 实际 KV 块 | 整轮 prefill token | TTFT p50 | TTFT p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 关闭 | 关闭 | 40,836 | 6,355,499 | 11.33 s | 23.87 s |
| 73 槽 | 关闭 | 34,318 | 4,590,683 | 5.40 s | 20.20 s |
| 73 槽 | 32 GiB | 33,674 | 4,520,075 | 5.38 s | 19.79 s |
| 8 槽 | 关闭 | 40,164 | 5,396,971 | 7.84 s | 21.96 s |
| 8 槽 | 32 GiB | 39,520 | 4,521,611 | 5.85 s | 20.39 s |

本批单次对照中，73 槽仅 GPU 缓存相对无缓存将 TTFT p50 降低 52.4%。增加 32 GiB CPU 缓存后，73 槽 p50 降低 0.3%，较早一次同槽位、同窗口的对照中则上升。8 槽压力档加入 CPU 缓存后，p50 降低 25.3%，p95 降低 7.2%。

73 槽下 CPU 恢复 21 次，整轮少算 70,608 个 prefill token。8 槽下 CPU 恢复 319 次，整轮少算 875,360 个 prefill token。KV 块数按剩余显存分配。每组单次运行，仅验证请求完成与输出长度，未记录逐 token 输出一致性。

<details>
<summary>分批 CuTe 实测 · 73 槽完整窗口与 8 槽短窗口</summary>

两档均使用 FP8 draft head、CuTe GDN verify、BF16 GDN 和 FP8 KV，并发上限 32。Mooncake Tool&Agent 的到达间隔拉长 5 倍。TTFT 按计划到达时间排除预热段，prefill 和 CPU 恢复次数统计整轮。

| GPU 快照槽 / trace 窗口 | CPU 缓存 | 实际 KV 块 | prefill token | TTFT p50 | TTFT p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 24 s | 关 | 32,000 | 978,780 | 3.65 s | 13.46 s |
| 8 / 24 s | 32 GiB | 32,000 | 820,044 | 2.67 s | 11.68 s |
| 73 / 120 s | 关 | 34,318 | 4,579,883 | 5.60 s | 20.57 s |
| 73 / 120 s | 32 GiB | 33,674 | 4,509,739 | 6.68 s | 21.95 s |

**8 槽压力档短测。** 两组各完成 126 条请求，trace 前 5 s 用于预热，89 条计入 TTFT。开启 CPU 缓存后恢复 55 次，少算 158,736 个 prefill token，TTFT p50 降低 26.9%。两组的运行日志均记录 `verify_core="cute"`，输入指纹一致。逐请求核对发现 62/126 条的贪心输出 token ID 摘要不同。原始记录在 `exp3-admission.4PDXU6/fast8.L5iK6W/`。

**73 槽默认容量。** 两组各完成 643 条请求，trace 前 24 s 用于预热，517 条计入 TTFT。KV 块数按剩余显存分配。CPU 缓存命中 23 次，恢复 5,696 个块，少算 70,144 个 prefill token。两组均无抢占，TTFT p50 和 p95 分别增加 1.08 s 和 1.38 s。两档均为每组单次测量，只能在相同回放窗口和容量策略内比较。73 槽记录在 `nvo-exp34-20261123/exp3-normal73.oAuZrMms/`。

</details>

<details>
<summary>8 槽 CUDA verify 对照 · 120 s 回放</summary>

两组各完成 643 条请求，trace 前 24 s 用于预热，517 条计入 TTFT。KV 块数按剩余显存分配。

| CPU 缓存 | 实际 KV 块 | prefill token | TTFT p50 | TTFT p95 |
| --- | ---: | ---: | ---: | ---: |
| 关 | 40,164 | 5,395,979 | 7.69 s | 21.64 s |
| 32 GiB | 39,520 | 4,521,611 | 5.45 s | 19.91 s |

**8 槽压力档（11 月 24 日，测试机 UTC+8）。** CPU 缓存恢复 323 次，整轮少算 874,368 个 prefill token。计分请求中 508/517 条 TTFT 更短，p50 下降 29.1%，p95 下降 8.0%。两组输入指纹一致，逐请求比对发现 305/643 条贪心输出 token ID 摘要不同。复测使用 CUDA verify 和 `hybrid_state_materialization="in_kernel"`，记录含逐请求探针与 CUDA Event。结果及 `cell.py` 位于 `exp3-admission.4PDXU6/readme8-full.RxSCSs/`。

</details>

<details>
<summary>历史 8 槽对照 · bd296c8 与 0a19f19</summary>

| 版本 | Draft head / GDN verify | TTFT p50，仅 GPU → 加 CPU | TTFT p95，仅 GPU → 加 CPU |
| --- | --- | ---: | ---: |
| `bd296c8` | FP8 / CUDA | 8.64 → 5.75 s | 22.38 → 20.67 s |
| `0a19f19` | BF16 / CuTe | 8.29 → 7.34 s | 22.44 → 22.47 s |

原始记录分别在 `resume-mtp-5090-1121a/out/prefix/pilot/table2/` 和 `resume-mtp-bf16head-5090-20261121/engine/pilot/table2/`。

</details>

## 抢占恢复

实验四默认按配置中固定的 4 个 DAPO prompt ID 回放，每题 16 条，共 64 条，固定 10,240 个 KV 块。下表为 11 月 23 日 RTX 5090 实测，取原回放的前四个完整到达组。当前默认计划的输入指纹与该批实测一致，覆盖 prompt token、到达时刻和生成预算。四臂使用 FP8 draft head / CuTe verify、逐行因果注意力、提案页预留，并启用等待可满足基础页需求的在途换出选项，各跑一次。

| 策略 | 整批耗时 | 累计生成停顿 | 重复抢占 | 重算 prefill token | 换入 GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 重算 | 144.73 s | 64.76 s | 4 | 59,812 | — |
| 重算＋水位 | 146.71 s | 76.94 s | 3 | 60,163 | — |
| Swap | 145.23 s | 46.97 s | 19 | 0 | 3.18 |
| Swap＋水位 | 144.60 s | 57.39 s | 10 | 0 | 2.41 |

停顿统计取四臂中发生过抢占的 22 条请求的并集，各臂均对这同一组请求累计相邻交付间隔超过 1 s 的部分，不含 TTFT。开启水位控制时，Swap 消除了重算，累计停顿少 25.4%。与纯 Swap 比，加水位后换入量少 24.3%，累计停顿却多 10.43 s。四组整批耗时相近，不能宣称稳定提速。四臂原始 JSON、manifest 和压力负载入口见 `nvo-exp34-20261123/mtp-watermark64.blNLWBDA/`。

<details>
<summary>历史 256 请求对照 · 12,288 个 KV 块</summary>

DAPO 16 道题，每题 16 条请求。四组使用相同输入、到达时间和输出长度，均完成 256 条请求。版本 `0a19f19`，BF16 draft head、CuTe verify，并发上限 32，固定 12,288 个 KV 块，关闭前缀缓存。

| 恢复方式 | 水位控制 | 受影响请求累计停顿 | 组完成时延 p50 | 重算 token |
| --- | --- | ---: | ---: | ---: |
| 重算 | 关 | 316.9 s | 439.0 s | 185,680 |
| 重算 | 开 | 305.5 s | 433.8 s | 172,514 |
| 换出 | 关 | 184.6 s | 474.5 s | 0 |
| 换出 | 开 | 226.4 s | 427.3 s | 0 |

累计停顿取四组中经历过抢占的 58 条请求，只计相邻输出间隔超过 1 s 的部分，不含 TTFT，也不是 GPU 停工墙钟时间。439.0 → 474.5 s 是组完成时延 p50，不是整批耗时；整批应查 `last_completion_s`。原始结果在 `exp4-kv12288-20261121/comparison.json`。

</details>

<details>
<summary>11 月 23 日 · 提案页与逐行因果注意力的正确性对照</summary>

11 月 23 日两次小规模正确性对照均使用 RTX 5090、8 条固定 prompt、每条 96 个贪心输出。关闭 swap 时，开放额外提案页使请求索引 4 的第二个 token 从 220 变为 198。关闭 verify Graph 后仍复现，只预留页但保持原提案视野则与基线逐 token 相同。该提案开关默认关闭。

在 40 个 KV 块、水位开启的压力对照中，每个 swap 臂均发生 3 次抢占。让本批等待可补齐必需页的 D2H 事件，实际等待 2 次，缺页让位次数从 5 降到 0。两次对照都在请求 0、输出索引 43 出现分歧，异步 swap 为 17775，等待策略与重算均为 87636。单请求强制换出再恢复的 96 个 token 与不中断运行一致。等待策略保留为诊断开关。关闭前缀缓存时延后构造恢复页表的 CPU 优化，改动前后各策略在这组输入上的输出一致。

该轮 GPU 回归为 71 项通过；压力对照的跨策略逐 token 断言失败，未进入无探针的整批性能验收。原始日志及逐 token 记录位于实验目录 `nvo-exp34-20261123/cont-hHcIZ9yA/`。历史 35.5 s 组时延差与较早的探针计时均未用于给本轮改动归因。

随后对同一分歧逐层采样。第一层 full attention 的 Q/K/V、32 个可见位置的 K/V 及 FP32 参考一致，实际 BF16 attention 输出的形状间最大差为 0.0078125。逐行使用独立因果长度的 decode 规划后，在原触发点，固定 5 行 Graph 和短草稿 eager 的最终隐藏态哈希相同。三种无 swap 页策略各自的 768 个 token 均与普通 target-only 参考一致。

换用该规划再做相同的 40 块压力对照，重算、异步 swap、等待释放的 swap 各发生 3 次抢占，各自 768 个输出都与 target-only 一致。重算重复处理了 276 个 token，两个 swap 臂分别向每个方向搬运 85,607,424 字节。等待策略同步了 2 次，使缺页让位从 4 次降至 0 次。该版本在 RTX 5090 上的 73 项回归均通过，原始输出见 `cont-hHcIZ9yA/row-gate/`。

</details>

## 当前复测与诊断

默认回放使用 FP8 draft head、CuTe verify、4 个候选和 2,048 个 batch token 预算，按固定输入、到达时间和输出长度做贪心回放。每组使用独立进程，输出到新目录。[运行命令](../README.md#性能配置与复现) · [默认配置](../benchmark/qwen35-9b.json)

- 前缀缓存默认跑五组：关闭缓存，以及 73 槽和 8 槽各自的仅 GPU / 加 32 GiB CPU 对照。GPU 快照与活动请求分池，每份 BF16 快照为 25.5 MiB。启用 CPU 缓存时使用 2 个 staging 槽，快照间隔为 512 token。
- 抢占恢复默认跑 64 条请求、10,240 个 KV 块，关闭前缀缓存，Swap 预算为 24 GiB。
- 每组保留逐请求 JSON 和 manifest。比较前核对输入指纹、实际 KV 块数、采样参数及运行状态。早期分批前缀复测和 64 请求抢占实测的 manifest 缺 Git revision，标记为 `official: false`。这些数字只对应各自的测试快照。

<details>
<summary>复现 BF16 draft head 的前缀缓存和抢占回放</summary>

在历史版本 `0a19f19f69fb940502d47ac0b5582a43e88f6913` 运行：

```bash
python -m benchmark.resume prepare --bf16-model "$BF16_MODEL" --fp8-model "$FP8_MODEL" --mtp-model "$MTP_MODEL" --out data/hist-inputs
```

```bash
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("data/hist-inputs/resume-9b-local.json").read_text())
cfg["matrix"] = {k: cfg["matrix"][k] for k in ("table2", "table3_pressure")}
for table in cfg["matrix"].values():
    table["engine_overrides"].update(mtp_draft_head_quantization="unquantized",
        mtp_draft_head_backend="separate", enforce_eager=False,
        quantization="w8a8_fp8", kvcache_dtype="fp8_per_token_head")
pressure = cfg["matrix"]["table3_pressure"]
pressure.update(capacity_policy="common", baseline_arm="recompute")
pressure["engine_overrides"]["num_kvcache_blocks"] = 12288
Path("data/hist-inputs/bf16-head.json").write_text(json.dumps(cfg))
PY
python -m benchmark.experiments pilot --config data/hist-inputs/bf16-head.json --out data/hist-run
python -m benchmark.resume render --batch data/hist-run
```

</details>

## 补充测量

<details>
<summary>11 月 22 日 · BF16 verify head 吞吐</summary>

W8A8 主模型、FP8 KV、BF16 GDN、FP8 draft head，GDN 验证使用 CUDA。每轮提议 4 个 token，每请求输出 96 个 token。基线与融合输出头交替运行，各预热 2 次、测量 12 次，取中位数。

| Batch | 端到端 tok/s，基线 | 端到端 tok/s，融合 | Decode tok/s，基线 | Decode tok/s，融合 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 227.18 | 228.26 | 255.94 | 257.18 |
| 4 | 580.58 | 583.84 | 615.70 | 619.28 |

两组输出 token 一致。记录缺 Git revision。原始结果在 `bf16-verify-tune.YNdo6J/engine/result-e2e.json`。

</details>

<details>
<summary>11 月 7 日 · 旧版 FP8 GDN 的容量、TPOT 与 PPL</summary>

关闭 MTP。容量测试使用 90% 显存，并发上限 64。TPOT 使用 1,024 token 输入、256 token 输出，每档并发测一组。PPL 在 WikiText-2 test 上计分 297,192 个 token，窗口 2,048、步长 512。

| 主模型 / KV | KV 容量（token） | TPOT C=1 | TPOT C=8 | PPL |
| --- | ---: | ---: | ---: | ---: |
| BF16 / 原精度 | 318,464 | 12.003 ms | 14.191 ms | 7.132 |
| W8A8 / 原精度 | 529,920 | 7.059 ms | 7.465 ms | 7.031 |
| W8A8 / FP8 | 1,043,504 | 7.090 ms | 7.442 ms | 7.035 |

容量与 PPL 记录在 `nvo-readme/data/rest-run/pilot/`，TPOT 记录在 `nvo-readme/data/resume-run/pilot/tableA_tpot/`。

</details>

<details>
<summary>历史单 token GDN 递归 kernel</summary>

24 层独立状态池，BF16 输入，冷 L2，CUDA Graph。表中为单层递归 kernel 的中位耗时（µs），不含卷积和输出归一化。FlashInfer 0.7.3 的 FP32 对照不计状态收集与回填。原始 revision 未记录。

| Batch | 自研 CUDA：FP8 state | FlashInfer：BF16 state pool | 自研 CUDA：FP32 state | FlashInfer：FP32 state |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4.52 | 3.24 | 6.23 | 5.21 |
| 8 | 8.02 | 11.01 | 20.91 | 22.56 |
| 16 | 12.93 | 21.85 | 43.77 | 43.69 |
| 32 | 22.61 | 45.74 | 88.23 | 90.32 |
| 64 | 47.27 | 91.69 | 177.88 | 179.63 |

</details>

<details>
<summary>旧版 FP8 GDN 快照的 GPU / CPU 容量对照</summary>

**GPU 实测。** Mooncake 前 300 s，预热 60 s，计入 1,475 条请求。到达间隔拉长 5 倍，并发上限 128。GPU 快照池 4 GiB，CPU 层开启时为 32 GiB。

| 配置 | 自然 KV（块） | 每请求实际预填充 | TTFT p50 | TTFT p95 | 捕获率 | GDN 快照缺失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无前缀缓存 | 60,480 | 9,417 | 7.43 s | 26.12 s | 0% | — |
| 仅 GPU 快照 | 44,348 | 6,456 | 3.28 s | 14.75 s | 67.5% | 0.0% |
| GPU + CPU 快照 | 43,687 | 6,455 | 3.33 s | 14.77 s | 67.6% | 0.0% |

**离线估算。** 同一 trace 前 30 min，预热 10 min，计入 7,883 条请求。用模拟前向估算每请求 prefill token 数。

| GPU 快照 | 仅 GPU（token/请求） | GPU + CPU 32 GiB（token/请求） | CPU 层减少 | CPU 恢复请求 |
| --- | ---: | ---: | ---: | ---: |
| 295 槽（4 GiB） | 5,721 | 5,716 | 0.1% | 47 |
| 73 槽（1 GiB） | 5,760 | 5,674 | 1.5% | 162 |
| 32 槽（0.45 GiB） | 6,031 | 5,668 | 6.0% | 810 |
| 8 槽（0.11 GiB） | 6,986 | 5,668 | 18.9% | 3,803 |

</details>
