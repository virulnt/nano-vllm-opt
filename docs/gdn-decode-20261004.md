# RTX 5090 / Qwen3.5-9B GDN kernel 测量（2026-10-04）

## 口径与证据边界

- 服务器 GPU：RTX 5090 32 GB，UUID `GPU-e5db2d7f-4eb9-e3a1-14b6-5a1078be2a82`；PyTorch 2.10.0+cu128、CUDA 12.8。
- 当前代码：基于 `27bb1cf255bfe6136cb908f37e82c21ae230036c`，加本地 `163944d8` 的两处 conv launch 参数分隔符修复。代码直接从本地拷贝到服务器；manifest 中保留基线 Git revision 和 dirty paths，具体源码 SHA256 在 manifest 的配置中。
- 几何：H/HV/K/V = 16/32/128/128，conv width=4；INT8 活动递归状态与 FP32 scale，BF16 conv state；24 个独立状态池，每池 capacity=32。
- 每格 3 个计时组，每组 warmup=20、samples=100；表中为汇总 300 个样本的 median / P90，单位均为 **µs/层**。
- CUDA Event 只包围顺序执行 24 层的 CUDA Graph，结果除以 24。输入恢复和 L2 清洗均在计时窗外。
- `steady_reuse`：同一输入与状态地址反复回放，不额外清洗 L2；**不保证 C=16 的活动工作集全部驻留 L2**。
- `flushed_l2`：每个计时样本前运行 256 MiB 缓冲区的 read-modify-write graph，再测被测 graph；清洗耗时不计入结果。
- 不锁 GPU 时钟；这些是同一合成工作负载的重复计时，不是多个独立模型负载。PDL 前驱 GEMM 的重叠收益不在测量范围内。
- 本报告不是端到端 TPOT，不替换 README 的毫秒表，也不把微基准加速外推为整模型加速。

## 1. README 四条路径的纯 GDN 算子链

直接调用当前生产 `Qwen3_5GatedDeltaNet._forward_projected`，唯一截断点是 `out_proj` GEMM：
未融合 Linear 入口保留 standalone FP8 activation quant，融合入口直接返回 payload/scale。
不构造或计入输入/输出投影 GEMM，不包含其他模型层、scheduler、attention、MLP。

包含：projected QKVZ/BA → causal conv → GDN recurrence → GatedNorm → FP8 activation payload/scale，以及必要的状态 gather/dequant/quant/scatter。
所有臂固定 `decode_frontend=cuda` 和 INT8 活动状态。CUDA core 两臂在 sm_120 上均融合 conv；“两者都开”再把 per-token FP8 量化融合进 core。
这里的 producer fusion 仅测 GDN 部分；README 的模型级开关还会影响 RMSNorm、MLP、Attention 等其他部分。

### 显式清洗 L2（median / P90）

| 执行路径 | C=1 | C=8 | C=16 |
| --- | ---: | ---: | ---: |
| FLA 递归，独立 norm/量化 | 58.248 / 58.343 | 110.397 / 110.524 | 156.157 / 156.331 |
| 仅 CUDA 解码 core | 10.489 / 10.493 | 14.504 / 14.589 | 24.765 / 24.829 |
| 仅 GDN 激活量化 producer 融合 | 49.364 / 49.447 | 100.569 / 100.711 | 145.624 / 145.832 |
| CUDA core + producer 融合 | 10.560 / 10.621 | 14.765 / 14.845 | 25.604 / 25.691 |

### 不额外清洗 L2（median / P90）

| 执行路径 | C=1 | C=8 | C=16 |
| --- | ---: | ---: | ---: |
| FLA 递归，独立 norm/量化 | 54.567 / 54.608 | 109.765 / 109.868 | 155.751 / 155.921 |
| 仅 CUDA 解码 core | 7.509 / 7.513 | 10.517 / 10.581 | 18.091 / 18.239 |
| 仅 GDN 激活量化 producer 融合 | 43.239 / 43.264 | 99.391 / 99.476 | 145.153 / 145.343 |
| CUDA core + producer 融合 | 7.663 / 7.681 | 10.665 / 10.687 | 18.351 / 18.436 |

### 执行与正确性验证

- 12 个 arm/batch 组合都通过 graph replay 对本路径 eager 的 payload、scale、递归状态和 conv state 逐位比较。
- CUPTI 在计时窗之外确认 baseline / producer_only 实际执行 FLA recurrent，core_only / core_producer 实际执行 CUDA core。
- graph 持有 `cu_seqlens_q`、slot、counter 直至销毁；正确性检查中 quant counter 复位为 0。
- 不声称 FLA 与 CUDA 路径相互逐位一致；上述正确性检查是各路径的 eager/graph 一致性。

### 本轮可支持的结论

- GDN 的 CUDA core 路径显著快于 FLA 算子链；这里包含直接访问状态池相对 FLA gather/dequant/requant/scatter 的收益。
- 仅测 GDN 时，core 内 per-token FP8 量化没有带来额外加速：C=16 显式清洗 L2 下，24.765 → 25.604 µs，反而增加约 3.4%。这不否定 producer fusion 在模型其他部分的收益。
- 尚未对 core 内量化的跨 CTA 收尾、cluster 调度、访存分别做 profiler/Nsight 消融，不把可能原因写成已证实根因。

### 本地文件

- `data/gdn-four-arms-20261004/result.json`：24 格结果、每格 300 个原始样本、分组中位数与实际 kernel 名。
- `data/gdn-four-arms-20261004/result.manifest.json`：硬件、版本、配置、命令、源码指纹。
- `data/gdn-four-arms-20261004/run_four_arms.py`：测量脚本。
- `logs/gdn-four-arms-20261004.log`：服务器完整输出。

服务器实际命令（在仓库检查目录，已设置 CUTLASS_DIR 和独立 TORCH_EXTENSIONS_DIR）：

```bash
uv run --no-sync --with ninja python data/gdn-four-arms-20261004/run_four_arms.py
```

脚本结束标记 `DONE`，12/12 正确性与 dispatch 检查通过；本地解析验证 24/24 结果、每格 300 样本。

## 2. 旧版 / 新版 kernel A/B

旧版取 `fa955ca36a01a0148d53fccd385275460aacd457` 的 operators 源码，新版为当前修复后的代码；两者在同一进程以不同 extension 模块名隔离加载。固定同一几何和 INT8 状态。

- 纯 core：旧/新都是 recurrent core + GatedNorm，输出 BF16，不包含 conv 和输出 FP8 量化。
- 完整链：旧版 `conv → core → standalone FP8 quant` 三 kernel，新版 `conv + core + FP8 quant` 单 kernel。
- 每档 batch 的旧/新输出和状态连续 8 步逐位一致。
- 此 A/B 的输入参数与四臂脚本独立生成；不要跨两个批次把微小绝对差值当作额外消融。

### 显式清洗 L2（median / P90）

| 变体 | C=1 | C=8 | C=16 |
| --- | ---: | ---: | ---: |
| 旧版纯 core | 9.116 / 9.132 | 12.712 / 12.751 | 22.141 / 22.188 |
| 新版纯 core | 6.471 / 6.492 | 10.065 / 10.145 | 17.540 / 17.588 |
| 旧版完整链 | 12.455 / 12.479 | 16.645 / 16.731 | 25.729 / 25.821 |
| 新版全融合链 | 10.496 / 10.579 | 14.675 / 14.760 | 25.509 / 25.596 |

纯 core 耗时下降 C=1/8/16 为 29.0% / 20.8% / 20.8%；完整链为 15.7% / 11.8% / 0.9%。

### 不额外清洗 L2（median / P90）

| 变体 | C=1 | C=8 | C=16 |
| --- | ---: | ---: | ---: |
| 旧版纯 core | 6.741 / 6.761 | 11.180 / 11.265 | 21.588 / 21.675 |
| 新版纯 core | 4.267 / 4.269 | 7.577 / 7.612 | 12.479 / 12.585 |
| 旧版完整链 | 10.283 / 10.344 | 15.531 / 15.569 | 25.004 / 25.129 |
| 新版全融合链 | 7.615 / 7.680 | 10.661 / 10.685 | 18.049 / 18.108 |

纯 core 耗时下降为 36.7% / 32.2% / 42.2%；完整链为 26.0% / 31.4% / 27.8%。

本轮支持“新版纯 core 更快、完整融合链收益对缓存条件敏感”，不能仅用 GDN 在模型中的占比解释全部性能现象。

本地文件：

- `data/gdn-kernel-ab-20261004/result.json`
- `data/gdn-kernel-ab-20261004/result.manifest.json`
- `data/gdn-kernel-ab-20261004/run_kernel_ab.py`
- `logs/gdn-kernel-ab-20261004.log`

原始 A/B 脚本保留服务器路径；重跑前需从旧 revision 提取 operators 源码到脚本的 OLD 路径，并配置独立 extension cache。服务器实际命令：

```bash
uv run --no-sync --with ninja python /root/autodl-tmp/nano-vllm-gdn-kernel-ab.py
```

## 3. 不同测量口径的隔离

- README 端到端 12 格重测：`data/readme-gdn-20261004/`，TPOT 单位 ms；单 seed、单组。
- C=16 整模型 CUPTI 诊断：`data/readme-gdn-20261004/profile-c16.json`，GDN core 约 520.5 µs/step，占 kernel duration 总和 6.8%。kernel duration 总和不是 wall TPOT，PDL 重叠可能重复计入。
- 本报告第 1、2 节：纯 GDN 算子链 / core，单位 µs/层，不加载模型权重、不执行 GEMM。
