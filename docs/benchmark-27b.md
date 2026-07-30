# 27B 单种子精简实验

配置：[benchmark/readme-27b.json](../benchmark/readme-27b.json)。目标是用有限付费机时覆盖简历的
量化与解码、混合前缀缓存、请求抢占恢复三条贡献，不重跑全部消融和 microbench。
旧 `readme-full.json` 与 4070S / 4B 结果保留，只有新数据完整、检查通过后才更新公开结果。

## 已确定的矩阵

| 项目 | 配置 | 次数 |
| --- | --- | --- |
| 权重显存与容量 | BF16 权重 / BF16 KV、FP8 权重 / FP8 KV；util=0.90、S=64、max_len=32768 | 各一次冷启动 |
| PPL | 上述两条路径，生产融合栈（`arm_set=production`）；完整 WikiText-2 **test**，ctx=2048、stride=512、cache chunk=256，prefix 关闭，显式 eager | 各一次 |
| 解码 TPOT | FLA 基线 / 全部优化；1024 输入、256 输出，C=1（不回归对照）与 C=64，S固定64 | 同一 seed，每档 3 组成对重复，AB/BA/AB |
| 前缀缓存 | 无缓存 / GPU / GPU+CPU；一个 GPU 快照预算 | 单 seed，各一次 |
| 持续压力恢复 | 重算 / 换出 / 换出+水位；一个压力档，prefix关闭；headline 为换出+水位 vs 重算 | 单 seed，各一次 |
| 固定抢占 | no_preempt / recompute / hybrid_swap；32768 输入、64 输出 | 一组，核对 swap 与 no_preempt 输出一致性 |

共 22 个普通 cell（表 1 占 12）+ 1 个固定抢占 group。group 内沿用原 harness 的两个 recovery worker，
每个 worker 带自己的无抢占参考；不新增独立量化 TPOT 表、独立融合消融或 microbench。
显式 `arms` 只选择已存在的执行臂，不改变其语义。旧样本量门槛仍保留为报告中的提示。

PPL 的 `max_corpus_tokens=null` 表示不截断，不能替换成4B旧值。两臂用 `arm_set=production`，
即与表 A TPOT 相同的生产融合栈（BF16 臂开 GDN frontend，FP8 臂融合全开），并显式
`enforce_eager=true` 做 teacher-forced cache-aware 评估。这是相对 4B 批次的协议变更：旧批次
PPL 用无融合 `QUANT_ARMS`，且路径配置覆盖了评估器的 eager 默认值，实际为 `enforce_eager=false`；
两批 PPL 不能并列。PPL 经 `forward_logits_chunked` 分块前向，不经 decode 步，不代表 decode 融合
kernel 或 INT8 前缀快照的质量。记录 corpus/tokenizer 指纹、实际 token 数与计分 token 数，
按总 NLL / 总计分 token 求 PPL，报告绝对差和相对差。

解码合成输入由现有确定性生成器固定；seed 不改变这些 prompt。服务的 seed 固定为20260929；
固定抢占 harness 的确定性 prompt 生成规则沿用原实现。不能把三次解码重复称为三个独立负载：
报告写作「同负载 3 次成对重复（AB/BA/AB）」，汇总的 Table 0 与表 1 注释会自动按单 seed 措辞。

## 尚需在目标卡标定

配置中的 `TBD` 会被加载器拒绝，避免把猜测当作冻结工作点。不得仅删除这些标记后运行。

1. **环境门禁**：核实实际 GPU UUID、显存、SM、驱动与依赖；确认两条 attention 路径、
   27B / 48 V 头、目标产物和生产 compile/graph 可用。不允许 silent fallback。
   将本地 `tests/benchmarks/` harness、完整语料和 trace 随环境一起准备；它们不在版本库中。
2. **容量探针**：按每张表的实际 S、最大长度、chunk、快照池、staging 与 backend 启动各臂，
   使用 `num_kvcache_blocks=-1` 读取自然容量。各性能表钉到其各臂最小容量；
   Table A 保留 auto。Table A 的容量不能直接代填其他表。校验 graph capture 后无 OOM。
3. **前缀工作点**：固定前120秒 trace，前10秒为缓存预热，输入截断32768，保留原输出长度。
   当前冻结 trace 的 cohort 为573条/seed；截断30/643条，移除约12.77%输入token。
   trace sha256 保持 `48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71`。
   GPU 快照预算先定4 GiB：按40.875 MiB/份取100槽（约3.992 GiB），CPU16 GiB、2个GPU中转槽。
   复核实际快照分配与 pinned 内存。用 no_prefix 的短 pilot 选择能够及时 drain 的拉伸系数，
   不扫描预算寻找 CPU 层正收益；CPU无增量也是有效结果。
4. **压力工作点**：固定长度16384输入/4096输出、S=64只是起点；换出CPU预算32 GiB。
   使用 recompute+水位关闭的短 pilot，根据驻留请求数、KV占用、抢占和队列趋势确认压力。
   选择1024或2048的步预算与一个到达率，必要时调整输入长度；不改变util来制造压力。
   若修改输入，确保 `max_model_len` 覆盖完整输入输出，并重测受影响的容量。
   不为追求正收益反复调参；两次有依据的候选尝试后仍不合适，停止并记录尚无有效工作点。
5. **正式时长**：压力 warmup180s、measurement600s、drain上限900s。
   不能为了时间预算提前截断仍未建立压力的测量。固定抢占是机制实验，不替代服务p95/p99。
6. **冻结身份**：填写 `calibration_note`，记录自然容量、最终钉值、工作点选择理由、GPU UUID、
   源码与未入库 harness 内容指纹、模型/FP8产物/语料身份、PCIe与pinned传输实测。
   目前旧 manifest 的 GPU 名称不能替代 UUID，运行前后须核对并归档；换实例后不混用表内结果。

探针与标定使用独立输出目录和临时配置，不进入正式批次；临时配置由
`benchmark/autodl/calibrate.py` 从本模板生成，不要改原4B配置。在本地完成配置和汇总测试后再开付费GPU。

## AutoDL 执行脚本

脚本在 [benchmark/autodl/](../benchmark/autodl/)。前置条件：sm_120 算子适配线程验证通过，且
01 冒烟通过后才能进入标定。除 00 与 `02 report`、04 外，各阶段都以 `setsid nohup` 脱离 ssh 会话，
日志写到 `/root/autodl-tmp/logs/<阶段>-<时间>.log`，末行 `EXIT=<code>`；中断后原样重跑同一命令即
续跑（pilot 带 `--resume`，固定抢占组整组重跑；输出目录里已有另一份配置时拒绝混跑）。

| 脚本 | 在哪跑 | 作用 |
| --- | --- | --- |
| `00_sync.sh` | arch 本地 | tar over ssh 同步当前检出，外加不入库的 `tests/`、`third_party/cutlass` 与 Mooncake trace；检出不含 sm_120 放行 change 时拒绝 |
| `01_env_check.sh` | AutoDL | GPU UUID/驱动/时钟/PCIe、capability=12.0、pinned H2D/D2H 带宽、`ulimit -l`、flash-attn BF16 prefill+paged decode 对拍、模型/trace/语料身份；10 个 CUDA extension JIT；BF16 与 FP8 各一次短 greedy 生成。不跑 GPU pytest |
| `02_calibrate.sh capacity [步预算...]` | AutoDL | 各性能表各臂短运行读自然容量（压力表按每个候选步预算各探一次），输出共同钉值 |
| `02_calibrate.sh stretch [拉伸...]` | AutoDL | 表 2 no_prefix 拉伸 pilot，钉到表 2 共同容量；默认 6/9、窗口 60 s |
| `02_calibrate.sh pressure <步预算> <到达率...>` | AutoDL | recompute、水位关闭单臂的压力 pilot，钉到该步预算的共同容量 |
| `02_calibrate.sh report` | AutoDL | 汇总各 TBD 建议值到 `suggested.json`；只给依据，不回填 |
| `03_formal.sh` | AutoDL | 用 `benchmark/readme-27b-frozen.json` 跑正式批次 |
| `04_render.sh [批次目录]` | 任意 | 纯 CPU 出表；有 blocker 时不出表 |

冒烟输出异常时，优先排查 `operators/attention/cuda/prefill.cuh` 的 `__CUDA_ARCH__ >= 900` STSM
写回分支：它在 sm_120 上首次执行，4070S 走的是 #else。标定建议值由用户确认后手工写入冻结配置，
同时填 `calibration_note`；脚本不自动开跑正式批次。

## 冻结后的运行

先将目标卡的校准结果写入独立配置 `benchmark/readme-27b-frozen.json`，确保没有 `TBD`，
模型路径存在，所有参与比较的臂使用相同的到达表和非目标资源。随后在 AutoDL 上执行
`benchmark/autodl/03_formal.sh`，结束后 `benchmark/autodl/04_render.sh`。

中断后原配置可加 `--resume`；它只跳过普通cell，固定抢占group仍会重跑。不要修改冻结配置后
向原输出目录追加结果。汇总支持精简臂及C=1/64，并显示样本量提示；显存不一致、缺失或失败格
仍阻止生成结果表。完整语料PPL虽只跑一次，仍需保存两臂的实际计分数与数据指纹。

## 结论与成本边界

- 解码两臂只支持组合收益，不能分别给 CUDA core 和 producer fusion 分配加速百分比；C=1 只作不回归对照。
- 前缀缓存分别报告无缓存→GPU+CPU与GPU→GPU+CPU，不能把全部收益都归给CPU层。
- 压力主表保留完成时延p95、TTFT p95、ITL p99、重算token、重复抢占、超时/未完成请求。
  单seed的分位数就是本次请求集结果，不构成跨负载稳定性证据；headline「换出+水位 vs 重算」
  只写成「该固定负载下」的一次观测。汇总在单 seed 下不再写「seed 间中位数」。以后补 seed 时另存
  配置并换输出目录，不向本批次追加；不得把多seed结果悄悄套用另一种统计口径。
- 固定抢占停顿包含调度与下一token生成，不等于纯PCIe传输耗时。无需为本轮增加压力事件停顿字段。
- 耗时是从 4B 批次每格耗时外推的估计，27B 尚无实测：正式批次约 2.5–4.5 小时（表 1 增加 C=1
  后约多 20 分钟），标定与准备约 1.5–2 小时，合计约 4.5–7 GPU 小时，按6.98元/小时约31–49元。
  最大不确定项是表 2 的拉伸系数与压力档 drain；不含量化、失败重跑。没有结果时不保证收益方向或幅度。
