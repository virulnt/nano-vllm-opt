# PagedEviction 在 block_size=16 下的重测

> 对应 `.superpowers/specs/2026-07-28-kvcache-block-size-16-design.md` §6。
> 环境：RTX 4070 SUPER 12GB，CUDA 12.8，torch 2.10.0+cu128，triton 3.6.0，
> commit `8c515c1`（main，工作区另有与本次改动无关的未提交文件，见文末）。
> 模型：`~/huggingface/Qwen3-4B`，原精度权重 + INT8 KV（B2 配置，`kvcache_dtype="int8"`），
> `kvcache_block_size=16`（新默认值），`enforce_eager=True`。
> 与 `results/archive/block256/paged-eviction.md`（block_size=256 时代）**不可直接拼表**：
> 组间口径不同（块粒度、`budget_blocks` 定义随之变化），仅同组内比较有效。
> 本机是台式共享 GPU，跑本次基准期间与另一个并行会话的长时间 benchmark
> （`benchmarks.mixed_batch_trace`）分时占用同一张卡，个别格因此撞上端口/显存
> 竞争被记为 OOM——已在对应小节标注，不代表引擎本身的容量上限。

## 一、覆盖范围（如实声明，非全量）

- **已覆盖**：驱逐决策开销微基准（block_size=16 与 256 对照）；
  `eviction_matrix.py` 四个场景（A/B/C/quality）在单一长度 4096、预算 2048 token 下
  全部跑过，四档对照（full/sliding/sink_recent/paged）除个别因环境或容量问题
  未产出数据的格外均有真实数据。
- **未覆盖**：第二档长度 8192；256 时代 spec 承诺的 `{4096, 8192}` 预算网格本身
  也未测（"已知实验缺口"），本次同样只做单预算点。
- **场景 C 过程中发现并修复了一个 `benchmarks/steploop.py` 的既有 TPOT 统计口径
  bug**（详见第五节）：固定池分批错开入场时，某条序列自己收尾的最后一步可能与
  新入场序列的预填充共享同一次 model forward，稳态过滤器（仅按时刻）漏判这种
  情况，导致 TPOT 虚高约 9~10 倍。根因不在引擎、不是这次 block_size 迁移引入的
  新问题，是被迁移放大到可见程度的既有缺口，已定位、修复并补了回归测试。
- 复现命令：
  ```bash
  .venv/bin/python -m benchmarks.eviction_overhead --block-size 16
  .venv/bin/python -m benchmarks.eviction_overhead --block-size 256
  .venv/bin/python -m benchmarks.eviction_matrix --scenario A --lengths 4096 --budget 2048 \
      --json results/kv-cache/eviction/data/eviction-matrix-block16-A.json
  .venv/bin/python -m benchmarks.eviction_matrix --scenario B --lengths 4096 --budget 2048 \
      --json results/kv-cache/eviction/data/eviction-matrix-block16-B.json
  .venv/bin/python -m benchmarks.eviction_matrix --scenario C --lengths 4096 --budget 2048 \
      --json results/kv-cache/eviction/data/eviction-matrix-block16-C.json
  .venv/bin/python -m benchmarks.eviction_matrix --scenario quality --lengths 4096 --budget 2048 \
      --json results/kv-cache/eviction/data/eviction-matrix-block16-quality.json
  ```

## 二、决策开销微基准（`eviction_overhead.py`）

| candidates | block_size | fused (us) | rescan (us) | slowdown | rescan 额外读 (MB) |
|--:|--:|--:|--:|--:|--:|
| 4 | 16 | 29.2 | 198.6 | 6.8× | 4.9 |
| 12 | 16 | 29.6 | 996.3 | 33.7× | 14.6 |
| 28 | 16 | 28.9 | 2436.4 | 84.4× | 34.1 |
| 4 | 256 | 30.7 | 5614.2 | 183.0× | 77.9 |
| 12 | 256 | 28.8 | 15871.6 | 551.0× | 233.6 |
| 28 | 256 | 28.7 | 36783.6 | 1281.9× | 545.0 |

**融合决策（`fused`）的单次延迟与 block_size 无关**（16/256 下都在 29~31us，
候选数 4→28 也几乎不变——决策只对 `score_sum` 做候选 gather + argsort，
不触碰 payload）。`rescan` 路径的延迟与额外读字节数随 block_size 线性缩放
（16 时代比 256 时代少读 16 倍），这是回扫路径自身受益于细粒度，不是本次要验证的
风险点。

**真正的风险点**是触发频率：block_size 从 256 降到 16 后，"每 block_size 步检查一次"
的驱逐触发频率理论上提高 16 倍。按 `fused` 单次决策 ≈29us 估算：

- block_size=256 时代：每生成 256 token 触发一次决策，单 token 均摊开销 ≈ 0.11us；
- block_size=16 时代：每生成 16 token 触发一次决策，单 token 均摊开销 ≈ 1.8us。

均摊开销从亚微秒级涨到个位数微秒级，相对稳态 TPOT（约 26~34 **毫秒**/token）
占比仍在万分之一量级，量级上可忽略——第三节的引擎级实测提供了更直接的证据。

## 三、场景 A：长输入短输出（4K 上下文，预算 2048 token = 128 块，单序列）

| 对照 | TPOT (ms) | 单序列块表峰值 | 池占用峰值 | 驱逐块数 | 回收块数 | prefill 驱逐次数 | decode 驱逐次数 | 输出吞吐 (tok/s) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| full | 34.3 | 260 | 260 | 0 | 0 | 0 | 0 | 26.1 |
| sliding | 26.5 | 129 | 129 | 131 | 131 | 1 | 7 | 32.7 |
| sink_recent | 26.4 | 129 | 129 | 131 | 131 | 1 | 7 | 32.8 |
| paged | 26.7 | 129 | 129 | 131 | 131 | 1 | 7 | 32.4 |

- **decode 期驱逐次数从 256 时代的"约 1 次"变成本次的 7 次**（同一批 128 个解码步内），
  直接印证了触发频率提高的预期；即便如此，`paged` 档 TPOT（26.7ms）相对 `full`
  （34.3ms）仍快 **22%**，决策开销未侵蚀 TPOT 收益。
- 三档驱逐策略在这个场景下 TPOT、块占用、驱逐块数几乎相同——单序列、短输出场景里
  驱逐候选集较小，三种候选排序策略的差异尚未被放大，需要场景 B/quality 才能分辨。

## 四、场景 B：长输入长输出（4K 上下文，1536 decode，预算 2048 token，单序列）

| 对照 | TPOT (ms) | 单序列块表峰值 | 驱逐块数 | prefill 驱逐 | decode 驱逐 | 输出吞吐 (tok/s) |
|---|--:|--:|--:|--:|--:|--:|
| full | **OOM**（`AssertionError`，KV 块不足） | — | — | — | — | — |
| sliding | 27.3 | 129 | 219 | 1 | 95 | 36.1 |
| sink_recent | 27.3 | 129 | 219 | 1 | 95 | 36.1 |
| paged | 30.5 | 129 | 219 | 1 | 95 | 32.4 |

- **`full` 档在这个长度+输出组合下直接分配不出 KV block、构建失败**——这不是驱逐
  更快的问题，是「没有驱逐这条路径在 12GB 卡上跑不通这个场景」，比场景 A 的
  "更快"结论更有说服力：驱逐在这里是可行性问题而非纯性能问题。
  另外两档（sliding/sink_recent）同样规模的池能正常调度，侧面印证 `budget_blocks`
  封顶不变式确实把峰值压住了。
- decode 期驱逐次数从场景 A 的 7 次涨到 95 次（1536 解码步、block_size=16 下
  更长的生成自然触发更多次驱逐），仍未观察到吞吐塌陷。
- **`paged`（30.5ms）比 `sliding`/`sink_recent`（27.3ms）慢约 12%**，三档驱逐块数
  完全相同（219），说明差异来自候选排序本身（`paged` 按范数比 argsort，
  `sliding`/`sink_recent` 按最旧优先，后者理论上是 O(1) 出队而非 O(n log n) 排序）——
  这是本次重测新观察到的、之前 256 粒度场景 A/B 未暴露的开销差异，
  16 粒度下触发次数更多，排序开销的相对占比被放大到可测量的量级。
  **未深入定位这 12% 具体花在哪一步**（候选收集、GPU 侧 argsort 还是 CPU 拷回），
  留作后续排查项，不外推到"paged 全面慢于 sliding"的结论——场景 A 里三者几乎相同。

## 五、场景 C：固定显存池并发吞吐（4K 上下文，预算 2048 token）

### 5.1 最初观察：疑似"抢占重预填充抖动"

第一次跑通场景 C 时，`sliding`/`sink_recent`/`paged` 三档 batch=3 的稳态 TPOT
全部高达 300ms 量级（相对 full 档 34ms 高约 9 倍），与
`benchmarks/eviction_matrix.py` 代码注释描述的"新块先开启、封闭后才驱逐，池刚好
装不下瞬时峰值触发抢占重预填充"现象表面吻合，第一反应是把固定 `+2` 块瞬时余量
改成按 token 等价换算（16 粒度下 `+32` 块）。重跑后 `paged` 恢复正常，但
`sliding`/`sink_recent` 依然抖动，且 `paged` 变正常只是因为那次恰好分到更小的
`kv_blocks`、算出的并发数从 3 降到 2——说明"容量余量不够"这个假设是错的。

### 5.2 用真实引擎实测定位根因：不是引擎问题，是 benchmark 自己的测量口径 bug

写了独立的最小复现脚本，monkey-patch `scheduler.preempt` 全程计数、逐步打印
`running`/`waiting`/每步墙钟，跑同样的 `sliding` 配置（batch 由 3 序列组成）：

- **全程零抢占**（`preempt_count=0`），逐步 wall time 稳定在 27~33ms，
  只有真正的 prefill 步（初始 ~1.1s、后续序列入场 ~0.4~0.7s）例外。
  即"抢占重预填充"这个猜测的机制根本没有发生。
- 真实发生的是：**池只够 2 条序列同时"跑在 decode"**（每条稳态占 129 块，
  一条全新序列的完整预填充需要 ceil(4096/16)=256 块——收口驱逐要等预填充
  完成才发生，所以新序列入场瞬间需要接近完整未压缩的块数）。第 3 条序列
  只能排队等前两条之一结束、释放约 129 块后才能开始自己的预填充。
  这本身是正常、预期的行为，**不是 bug**。
- 用 `benchmarks.steploop.run_with_latency` 直接跑同一配置并打印逐序列
  `tpot_steady_mean_s`：seq1/seq2（先跑完的两条）稳态段是 `None`（被现有的
  "稳态起点=最晚出首字时刻"过滤器正确排除），但**后跑的第 3 条序列**的
  稳态均值里混进了一个 0.605 秒的畸高间隔——这条序列自己收尾的最后一步，
  恰好和第 2 条序列刚释放池空间、第 3 条序列开始预填充这一步共享了同一次
  `llm.step()`（decode 与 prefill 在同一次 model forward 里合批是 nano-vLLM
  调度器的正常行为），那一步的墙钟时间里绝大部分是预填充成本，却被整段记成了
  这一个 decode token 的间隔。

`benchmarks/steploop.py` 现有的"稳态起点"过滤（`steady_from = max(首字时刻)`）
只能排除"批次内所有序列还没到齐"这一段，排除不了"固定池分批错开入场"场景下
——序列已经过了稳态起点很久之后，后一波新入场序列的预填充仍然可能和它自己
收尾的最后几步共享同一次 forward。这是 `steploop.py` 里预先存在的口径缺口，
不是这次 block_size 迁移引入的新 bug，但被这次迁移放大到肉眼可见的程度：
block_size=16 下 `budget_blocks=128` 很大，池只够放下 2~3 条序列，"分批错开
入场"从边角场景变成了场景 C 的常态。

### 5.3 修复：`benchmarks/steploop.py` 按"本步是否混有预填充"逐 token 过滤

`llm_engine.step()` 本就返回 `prefill_tokens` 计数，之前 `run_with_latency` 直接
丢弃（`outputs, _, _ = engine.step()`）。改为：`step_had_prefill = prefill_tokens > 0`
时，本步产出的所有 token 间隔标记为"污染"，`tpot_steady_mean_s` 额外排除污染
间隔（在原有的时刻过滤之外，两个条件都满足才计入稳态）。回归测试
`tests/benchmarks/test_steploop.py::
test_steady_state_excludes_intervals_polluted_by_same_step_prefill` 复现了这个
"污染间隔的 token_t 恰好等于 steady_from、仅按时刻过滤会漏判"的边界情况。

### 5.4 修复后的真实数据

| 对照 | batch | TPOT 稳态 (ms) | 单序列块表峰值 | 池占用峰值 | 驱逐块数 | 输出吞吐 (tok/s) |
|---|--:|--:|--:|--:|--:|--:|
| full | 1 | 33.6 | 260 | 260 | 0 | 26.5 |
| sliding | 3 | 26.9 | 129 | 258 | 393 | 44.2 |
| sink_recent | 3 | 26.7 | 129 | 258 | 393 | 44.2 |
| paged | 3 | 27.9 | 129 | 258 | 393 | 43.0 |

三档全部干净、batch=3 全部达成、TPOT 全部在正常量级（比 full 快 17~20%），
与场景 A 的方向一致。至此场景 C 的并发吞吐结论**可信**：驱逐把单序列占用压到
1/2（129 对 260 块），同一个池能多装约 2 倍并发，总吞吐相应提升——这是
`results/archive/block256/paged-eviction.md`（256 时代）里"论文 3.1× 吞吐来自批容量扩大"
卖点在 16 粒度下的初步印证（仍是单一预算点/单一长度，不能直接等同论文的 3.1×，
只是方向一致）。三档驱逐策略（sliding/sink_recent/paged）在这个场景下的
TPOT/吞吐差异同样很小，和场景 A 一样不足以分辨优劣，需要 quality 侧的证据
（第六节）。

`benchmarks/eviction_matrix.py` 里之前误加的"按 token 等价缩放容量余量"改动
已撤销（`per_seq = budget_blocks + 2` 恢复原样，该公式本身没问题，问题始终在
`steploop.py`）。

## 六、Quality：needle 恢复率（4K 上下文，depth 0.1/0.5/0.9，每格 5 样本）

| 对照 | depth=0.1 | depth=0.5 | depth=0.9 |
|---|--:|--:|--:|
| full | OOM | OOM | OOM |
| sliding | 0.00 | 0.00 | 1.00 |
| sink_recent | OOM | OOM | OOM |
| paged | **1.00** | **1.00** | **1.00** |

- `full` 与 `sink_recent` 两档 OOM（`AssertionError`，无消息文本）。怀疑与这几格
  紧邻在另一并行会话的显存刚释放之后运行、GPU 侧碎片/驻留尚未完全回收有关
  （`sliding`/`paged` 是后跑的两格，成功了）；**没有确认根因**，不排除是真实的
  容量边界问题，需要在独占 GPU 环境下重跑排除环境因素才能下结论。
- **`sliding` 与 `paged` 的对比是本次最干净的信号**：`paged`（范数比排序，
  信息量高的 token 优先保留）在三个深度全部 100% 命中密钥；`sliding`
  （无保护的最旧优先驱逐）只在 depth=0.9（密钥离末尾最近、落在未封闭尾块/
  近期窗口内不受驱逐影响）命中，depth=0.1/0.5（密钥在上下文早/ 中段，
  会被"最旧优先"淘汰）完全丢失密钥。
- 这**直接支持了本次迁移在 spec Motivation 里的核心预期**：细粒度（16）+
  按重要性排序的驱逐（paged）比粗粒度或无差别驱逐（sliding）更能保住语义关键的
  token。但样本量很小（每格 5 条、只测了一个长度），且 `full`/`sink_recent`
  两档基线缺失（尤其 `full` 缺失意味着无法验证"paged 相对无驱逐上界是否无损"），
  不能当作充分证据，只能说方向上和预期一致。

## 七、结论与未覆盖

- 触发频率提高 16 倍在四个场景内**均未**暴露决策开销问题：A/C 三档驱逐策略 TPOT
  互相接近且都快于 `full`；B 观察到 `paged` 比另两档慢约 12%（候选排序开销，
  未定位到具体环节，留作后续排查项，不外推为"paged 全面更慢"——A/C 里三者接近）。
- 场景 C 最初呈现的"抢占重预填充抖动"经排查确认是 `benchmarks/steploop.py` 的
  TPOT 统计口径 bug，不是引擎容量问题；修复后场景 C 的并发吞吐数据可信，
  方向上支持"驱逐扩大固定池并发数、提升总吞吐"（256 时代 spec 里"论文 3.1×
  吞吐来自批容量扩大"卖点的初步印证，仍只是单点数据，不等同论文倍数）。
- Quality 信号（第六节）方向上支持"16 粒度 + paged 应该比粗粒度/无差别驱逐更接近
  论文质量曲线"的核心预期，但基线不全（`full`/`sink_recent` OOM）、样本量小，
  不是充分证据，需要独占 GPU 环境重跑排除环境因素后才能扩大结论范围。
- `benchmarks/steploop.py` 的修复影响所有使用 `run_with_latency` 的 benchmark
  （`perf_matrix.py`、`prefix_ttft.py`、`kv_engine_scan.py`），本次只验证了它在
  eviction_matrix 场景 C 下的效果，其余 benchmark 若历史上跑过"固定池分批入场"
  类场景，其归档的 `tpot_steady_mean_s` 数字也可能受过同样的污染，未逐一回溯核实。

## 八、工作区状态说明

跑本次基准时，仓库工作区还存在与 block_size 迁移无关的其他未提交改动
（`benchmarks/activation_quant_analysis.py`、`benchmarks/mixed_batch_trace.py`、
`configs/benchmarks/w8a8.json` 等），部分来自同一台机器上并行运行的另一个会话。
这些文件未被本次改动触碰，manifest 里的 `git_dirty_files` 如实记录了当时的完整
脏文件列表，仅供复现时核对环境，不代表本次变更范围。
