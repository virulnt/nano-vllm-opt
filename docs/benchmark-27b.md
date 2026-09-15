# 27B 单种子精简实验

配置：[benchmark/readme-27b.json](../benchmark/readme-27b.json)。目标是用有限付费机时覆盖简历的
量化与解码、混合前缀缓存、请求抢占恢复三条贡献，不重跑全部消融和 microbench。
旧 `readme-4b.json` 与 4070S / 4B 结果保留，只有新数据完整、检查通过后才更新公开结果。

## 已确定的矩阵

| 项目 | 配置 | 次数 |
| --- | --- | --- |
| 权重显存与容量 | BF16 权重 / BF16 KV、FP8 权重 / FP8 KV；util=0.90、S=64、max_len=32768 | 各一次冷启动 |
| PPL | 上述两条路径，生产融合栈（`arm_set=production`）；完整 WikiText-2 **test**，ctx=2048、stride=512、cache chunk=256，prefix 关闭，显式 eager | 各一次 |
| 解码 TPOT | FLA 基线 / 全部优化；1024 输入、256 输出，C=1（不回归对照）与 C=64，S固定64 | 同一 seed，每档 3 组成对重复，AB/BA/AB |
| 前缀缓存 | 无缓存 / GPU / GPU+CPU；一个 GPU 快照预算 | 单 seed，各一次 |
| 服务压力恢复（B2） | 重算 / 换出 / 换出+水位；ServeGen deepseek-r1 推理负载（73 个 client，从 20:00 起 20 分钟，保留完整长尾），prefix 关闭，各臂自然容量，S 默认 128 | 单 seed，各一次；同一到达表 |
| 固定抢占 | no_preempt / recompute / hybrid_swap；32768 输入、64 输出 | 一组；同步 swap 须与 no_preempt 逐 token 一致，异步 swap（主表行）只记录差异：它改变另一条请求的 decode 批结构，混批与纯 decode 的 GDN kernel 数值不同 |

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
4. **服务压力工作点（B2）**：负载是 ServeGen（NSDI'26）公开的 deepseek-r1 client×时段参数
   生成的推理负载，数据固定在上游 commit `d70c8b2`、目录指纹写在模板里，由
   `benchmark/servegen_trace.py` 按上游数据语义生成：73 个 client 全集，每个 client 每个 600 s
   窗口按自己的速率与 Gamma/Weibull 间隔形状到达，保留相对流量；输入/输出上限取数据最大值
   57284/32768（即不截断长尾），`max_model_len` 相应为 90112。与上游生成器有一处有意差异：
   上游把 ceil(λT) 个间隔缩放铺满窗口，末个到达落在终点被滤掉，每窗口系统性少 1 个请求、
   λT<1 的低流量 client 恒为 0，缩到单卡流量时会扭曲相对流量；这里改为平稳更新过程
   （间隔均值缩放到 1/λ、形状与 CV 不变、窗口前预热），期望请求数为 λT。时段从 20:00 起取
   warmup+measurement 长度（当前 20 分钟），drain 不再产生新请求。它是「生产数据驱动的合成推理负载」，不是 Qwen3.5 的真实
   业务流量；长度字段共用同一分位数是上游建模假设。每请求独立 prompt、prefix 关闭，不覆盖
   共享前缀收益。
   容量用各臂自然容量（`capacity_policy=natural`）：固定显存比例、S、最大长度与执行配置，
   swap staging 等显存成本计入结果，结果是容量、恢复方式与水位策略的共同效果，不全归因于
   「搬运比重算快」；机制对照由固定抢占表承担。
   `02_calibrate.sh capacity` 对 S=128/256 各探一次自然容量；`02_calibrate.sh servegen <S>
   <rate_scale...>` 跑 recompute 单臂的基线 pilot。选 `servegen_rate_scale` 只看服务是否可持续：
   测量段完成率不低于实际到达率的 90%、系统内请求数（等待 + 运行）末段不明显高于首段、
   无超时/未完成，并人工确认 TTFT/TPOT 可接受；`report` 只列出通过前三条的候选及其延迟，
   不自动选点，也不给压力表钉值。**是否出现抢占不参与选择**，零抢占是有效结果
   （`require_preemption=false`，汇总只提示不否决）。S 默认 128，只有同一负载下
   128 的并发上限限制准入、而 256 改善排队或完成且 TPOT 可接受时才改 256。
   选定后三臂统一 S、到达表与其余非目标配置。首轮固定长度方案（S=64/128、16k 输入、钉小
   或满 KV）两次都没有得到有效工作点，保留在 `make-pressure` 里只作历史复现。
5. **正式时长**：B2 warmup 300 s、measurement 900 s、drain 上限 2400 s（保留 32k 输出长尾，
   最长请求需要十几分钟到数十分钟）；实际值以 pilot 为准写进冻结配置。不能为了时间预算
   截断仍未完成的长尾请求，超时/未完成逐臂报告。固定抢占是机制实验，不替代服务 p95/p99。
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
| `02_calibrate.sh capacity [步预算...]` | AutoDL | 各性能表各臂短运行读自然容量（ServeGen 压力表按 `PRESSURE_SEQS`，默认 S=128/256 各探一次），输出共同钉值 |
| `02_calibrate.sh stretch [拉伸...]` | AutoDL | 表 2 no_prefix 拉伸 pilot，钉到表 2 共同容量；默认 6/9、窗口 60 s |
| `02_calibrate.sh pressure <步预算> <到达率...>` | AutoDL | 旧固定长度压力档的 pilot（钉共同容量），ServeGen 模板下拒绝 |
| `02_calibrate.sh servegen <S> <rate_scale...>` | AutoDL | B2 基线 pilot：recompute 单臂、自然容量，按 rate_scale 各跑一次；`report` 给出队列稳定的候选 |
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
- B2 压力表报告三臂在同一到达表下的完成时延 p95/p99、TTFT p95、ITL p99、每请求最大输出间隔
  p99、被抢占请求数、重算 token、各臂 KV 容量、超时/未完成。零抢占时只报告「该负载下未发生
  抢占」，不给恢复方式的收益结论。跨臂分析受影响请求时按同一 request_id 对齐（observation 的
  `cohort_request_stats`），不各自挑被抢占请求比较；最大输出间隔含调度与批内干扰，不是纯
  抢占损失。单 seed 的分位数只代表本次请求集。以后补 seed 时另存配置并换输出目录，不向本批次
  追加；不得把多 seed 结果悄悄套用另一种统计口径。
- 固定抢占停顿包含调度与下一token生成，不等于纯PCIe传输耗时。无需为本轮增加压力事件停顿字段。
- 耗时是从 4B 批次每格耗时外推的估计，27B 尚无实测：正式批次约 2.5–4.5 小时（表 1 增加 C=1
  后约多 20 分钟），标定与准备约 1.5–2 小时，合计约 4.5–7 GPU 小时，按6.98元/小时约31–49元。
  最大不确定项是表 2 的拉伸系数与压力档 drain；不含量化、失败重跑。没有结果时不保证收益方向或幅度。
