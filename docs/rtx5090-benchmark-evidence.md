# Qwen3.5-9B 在 RTX 5090 上的测试记录

测试于 2026 年 11 月。结果路径均相对于测试机的 `/root/autodl-tmp/`。[运行命令](../README.md#性能配置与复现)

## FP8 GEMM 与量化

11 月 13 日，CuTe 与 cuBLASLt 默认算法使用相同的 E4M3 输入、标量 scale 和 BF16 输出。Decode、prefill 各测 21 个形状，几何平均加速比分别为 **1.19 倍、1.08 倍**。Prefill 有 16 个形状更快，最大回退为 4.19%。

11 月 21 日测量主模型权重与 KV 容量（`bd296c8`）。两组均开启 MTP，使用 FP8 draft head、FP8 KV 和 BF16 GDN。显存比例 0.9，并发上限 16，最大序列长度 32,768，每个 KV 块容纳 16 个 token。

| 主模型 | 主模型参数 | KV 块数 | KV 容量（token） |
| --- | ---: | ---: | ---: |
| BF16 | 16.68 GiB | 24,882 | 398,112 |
| W8A8 | 10.23 GiB | 48,159 | 770,544 |

GEMM 记录在 `nvo-dispatch-regression-20261113/results/benchmark/summary.json`。容量记录在 `resume-mtp-5090-1121a/out/capacity/pilot/tableA_capacity/`。

## GDN 解码与 MTP 验证

**单 token 解码。** 使用第 0 层的模型权重，从已投影的 QKVZ、BA 计时到 `out_proj` 输出。两种主模型都用 BF16 递归状态，表中 CUDA / CuTe 指 GDN 解码后端。每轮 CUDA Graph 回放遍历 128 个打乱的请求槽，计时外重置状态。固定 seed 43，每次测 21 轮，取三次运行中位数的中位数。

| Batch | BF16 主模型，CUDA | BF16 主模型，CuTe | W8A8 主模型，CUDA | W8A8 主模型，CuTe |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.70 µs | 30.26 µs | 15.46 µs | 16.01 µs |
| 4 | 24.96 µs | 27.01 µs | 20.67 µs | 22.72 µs |
| 16 | 42.24 µs | 43.26 µs | 32.26 µs | 32.26 µs |

**MTP 验证。** B=1，4 个候选、5 个位置。从投影后的 QKV 计时到门控输出，含卷积和递归状态检查点。每个 seed 取 Graph replay 中位数，最后一列再取三者中位数。此批融合验证仅测 B=1。

| 单层耗时（µs） | seed 17 | seed 18 | seed 19 | 中位数 |
| --- | ---: | ---: | ---: | ---: |
| FlashInfer 分步 | 8.21 | 8.22 | 8.22 | 8.22 |
| CUDA 卷积 + CuTe 递归与归一化 | 7.92 | 7.94 | 7.99 | 7.94 |
| CuTe 融合卷积、递归与归一化 | 7.25 | 7.27 | 7.27 | 7.27 |

解码数据来自 `gdn-t1.zTdn/confirm{1,2,3}.json`（manifest 缺 Git revision），MTP 数据来自 `conv5.moh7/strided{1,2,3}.json`。

## 混合前缀缓存

Mooncake Tool&Agent 前 120 s，到达间隔拉长 5 倍。643 条请求中，前 24 s 用于预热，余下 517 条计入 TTFT。两批均用 8 个 GPU 快照槽和 BF16 GDN，并发上限 32。每行比较同一版本开启 32 GiB CPU 缓存前后的延迟。

| 版本 | Draft head / GDN verify | TTFT p50，仅 GPU → 加 CPU | TTFT p95，仅 GPU → 加 CPU |
| --- | --- | ---: | ---: |
| `bd296c8` | FP8 / CUDA | 8.64 → 5.75 s | 22.38 → 20.67 s |
| `0a19f19` | BF16 / CuTe | 8.29 → 7.34 s | 22.44 → 22.47 s |

原始记录分别在 `resume-mtp-5090-1121a/out/prefix/pilot/table2/` 和 `resume-mtp-bf16head-5090-20261121/engine/pilot/table2/`。

## 抢占恢复

DAPO 16 道题，每题 16 条请求。四组使用相同输入、到达时间和输出长度，均完成 256 条请求。版本 `0a19f19`，BF16 draft head，并发上限 32，固定 12,288 个 KV 块，关闭前缀缓存。

| 恢复方式 | 水位控制 | 受影响请求累计停顿 | 组完成时延 p50 | 重算 token |
| --- | --- | ---: | ---: | ---: |
| 重算 | 关 | 316.9 s | 439.0 s | 185,680 |
| 重算 | 开 | 305.5 s | 433.8 s | 172,514 |
| 换出 | 关 | 184.6 s | 474.5 s | 0 |
| 换出 | 开 | 226.4 s | 427.3 s | 0 |

累计停顿取四组中经历过抢占的 58 条请求，只计相邻输出间隔超过 1 s 的部分。原始结果在 `exp4-kv12288-20261121/comparison.json`。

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
