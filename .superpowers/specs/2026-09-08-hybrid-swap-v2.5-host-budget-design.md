# V2.5：把 GDN 纳入 swap host 字节预算

状态：**已确认，实施中**。  
基线：`9e86046f`。这是现有 request swap 的收尾，不是 V3-A prefix offload。
本文件是独立 V2.5 spec，不覆盖旧 swap spec 的实测记录。

## 1. 目标与范围

**一个预分配 pinned 页池，KV 和 GDN 从同一个 free list 领页；预算不足就按现有配置 recompute/reject。**

当前 `myvllm/engine/hybrid_swap.py:193`、`:199` 的 GDN host 张量按
`max_checkpoints` 分配，不受 `hybrid_swap_host_bytes` 约束。本轮删除这项额外大分配。
保留现有 GPU staging、请求冻结、stream/event、generation、恢复和错误隔离流程。

按个人项目控制规模：

- 不做通用内存框架、first-fit、buddy allocator、compaction 或后台线程。
- 不新增 granule 调参项，不修改 GDN kernel，不改 KV GPU layout。
- 不接 prefix cache、GPU promotion、selective replay；prefix/swap 继续互斥。
- 不为了复用给 V3-A 预建抽象，不增加完整监控系统，不要求大规模 serving sweep。
- 异步安全、raw-byte identity 和预算上限不能因为简化而省略。

## 2. 简化方案：沿用 KV chunk 大小作为 host 页

不采用之前讨论的 0.5 MiB 细 granule。直接令：

```text
page_bytes = kv_chunk_bytes(payload, scale, chunk_blocks)
index_bytes = max_checkpoints * max_blocks_per_checkpoint * 8
page_count = floor((hybrid_swap_host_bytes - index_bytes) / page_bytes)
arena = pinned uint8 tensor [page_count, page_bytes]
```

`index_host` 仍单独分配，但从总预算扣除。预算换算集中在 `HybridSwapManager`
构造期；ModelRunner 传字节预算，不再自己换算 KV-only capacity。

契约为 **manager 显式分配的 pinned tensor storage 总字节数不超过预算**，不是整个
进程 RSS 或 PyTorch allocator reserved bytes 的上界，也不保证任意预算都不会触发系统 OOM。
启动日志打印预算、arena、索引、页大小/数量和单份 GDN 实际字节/占页字节即可。

### 存储布局

- 一个 KV chunk 占一页：页内先 payload、后 scale。用共享 storage 的 typed views
  还原现有 chunk shape，保留 `[:, :, :count]` 尾块 copy，不把非连续尾块 flatten。
  校验 scale offset 的 dtype alignment；payload/scale 同分配、同释放。
- 一份 GDN 占 `ceil((conv_bytes + recurrent_bytes) / page_bytes)` 页。
  逻辑字节流为 `[conv | recurrent]`，两者允许共用一页；物理页不要求相邻。
- GDN 使用现有连续 `conv_staging`、`recurrent_staging` 的 uint8 views，按逻辑偏移与
  页边界的交集做 D2H/H2D。只需一个小的 span 迭代 helper，不引入通用序列化协议。
  不使用会新分配 storage 的 `.reshape()`/`.contiguous()` 补救布局。
- checkpoint 保留 `host_chunks` 作为 KV 页列表，增加 `gdn_pages`。页只是存储粒度，
  checkpoint 仍在同一 token boundary、同一个 completion event 后整体发布。

这是有意接受的空间换简单：若页为 16 MiB，49.5 MiB GDN 占 4 页，即 64 MiB，
浪费 14.5 MiB（约 GDN 原始大小的 29%）。不是最省内存，但已实现统一预算与运行期互借，
且基本不改 KV 搬运路径。FP8 页大小可能略小于 16 MiB，必须按真实 geometry 核算。
GDN 尾页浪费小于一页，KV 沿用现有最后一个 chunk 的空余；两项均计入准入成本。
若后续实测证明空间浪费或小页拷贝次数构成瓶颈，再单独考虑细粒度方案。

### 准入与回收

```text
needed = ceil(num_blocks / chunk_blocks) + gdn_pages_per_checkpoint
校验 source → 检查 lease 和总空闲页 → 一次领齐 → 注册 record → 排入 copy
```

- 只维护一个页 ID free list；总页数足够就能分配，不要求连续、不扫描空闲区间。
- 排队前失败立即归还全部资源；已有 CUDA copy 入队后，沿用现有 failure event/drain。
- D2H 完成只释放 GPU source，不释放 host 页；restore 消费或安全 discard 后才归还。
- 无法确认 stream 停止时沿用 quarantine，相关页保留到 teardown，禁止放回 free list。
- 增加一个容量不足异常（`RuntimeError` 子类）；scheduler 只把它当 overflow。
  其他内部/设备错误显式报错，不混入 recompute 统计。不重写 scheduler 状态机。
- 固定预算时，提高 `max_checkpoints` 只增加有界索引/lease/event 元数据；不会预留更多
  GDN host 副本。索引也在预算内，因此可用数据页可能少量减少。

## 3. 配置决定：不要再自动按 checkpoint 数分配大内存

- 保留现有字段，不新增模式或兼容开关。
- `preemption_recovery="hybrid_swap"` 时要求显式正数 `hybrid_swap_host_bytes`；
  `None` 报错并说明如何设置。不保留 count-based 自动 sizing，避免同一个事故入口继续存在。
- 默认 `recompute` 不受影响；未启用 swap 不分配 arena。
- 保留当前“至少装得下一个满长度 checkpoint”的启动检查，改为包含 GDN 与索引。
  预算太小在分配 pinned pool 前报出所需最小值，不静默加大预算。
- `hybrid_swap_max_checkpoints` 仍是同时持有 checkpoint 的上限；字节不足可以先于它触发。
- 同一个旧预算现在要容纳 GDN，因此可驻留 checkpoint 数可能下降。这是明确的语义迁移，
  不是性能回归的隐藏原因。示例和 benchmark 必须同步给预算。

## 4. 执行步骤（四步即可）

### P0：补最小失败测试，留一个旧路径基线

主要修改 `tests/engine/hybrid_swap/test_chunked_staging.py`，必要时单独放一个小的 CPU
页池测试文件；复用现有 state-machine/GPU 测试，不复制整套 harness。

先覆盖：预算含 GDN/scale/index、预算边界、显式预算要求、满长度最小容量；同一预算下
改变 checkpoint 上限不增加大块 pinned allocation；KV 与 GDN 释放的页可互换使用。
用人工算出的期望值作 oracle，不调用待测预算 helper 得到期望值。

改实现前，在可用 GPU 上保留一组旧版 8K transfer timing 和一次现有固定 trace 输出。
只为判断本次存储改动有无明显退化，不重新研究 swap/recompute crossover。

### P1：替换 host storage，保持传输接口与时序

主要改 `myvllm/engine/hybrid_swap.py`：页数/预算计算、arena/views、GDN span helper、
原子领取/释放，以及容量异常。GPU staging 数量不变，不新增热路径大 tensor。

通过条件：

- 非连续 host 页、多 chunk 和 partial tail 都能 round-trip。
- BF16、INT8、FP8 KV 与 scale、conv、FP32 recurrent 逐字节一致。
- 人为制造页不足后，lease/free pages/record 不变；再次正常申请成功。
- 既有 abort、失败 drain、quarantine、stale generation 测试继续通过。
- 池占用按所有未释放 record 统计，包括在途与隔离；不得只统计 SWAPPED。
- `checkpoint_bytes()` 保持有效状态/传输字节语义，不把 arena padding 算作 PCIe bytes；
  另用简单属性或测试核算 allocated/leased bytes，不扩展 serving metrics 框架。

### P2：接 Config/runner，改必要调用者

主要改 `myvllm/config.py:343`、`myvllm/engine/model_runner.py:344` 与
`myvllm/engine/scheduler.py:450`。runner 传预算，scheduler 缩窄 overflow 异常捕获。
同步更新直接构造 manager 的测试 fixture，删除旧的“按 lease 预留 GDN”断言，换成总预算断言。

`tests/benchmarks/hybrid_swap_bench.py:485` 的 LLM 构造尚未传 host 预算，需要补 CLI→子进程
config→LLM 的传递及 manifest 记录。`bench_serving.py`/`serving_common.py` 已有预算入口，
只修必要校验和示例，不重新设计 stage 配置。

通过条件：真实入口收到的是总预算；缺预算显式失败；recompute 不受影响；recompute/reject
两种 overflow 行为都有测试，内部错误不会被伪装成容量不足。

### P3：小规模验证与文档收口

- 跑下面的定向 CPU/GPU 回归；真实模型沿用现有固定 trace，先 BF16 权重 + 原精度 KV，
  再补 FP8 KV 一格，覆盖 prefill/decode 抢占。与各自同 trace 基线比较 greedy tokens。
- 固定安全预算测试 `max_checkpoints=1/8/48` 的 pool allocation；大上限不等于要同时启动
  48 个真实请求。低预算测试正常 overflow，不尝试重现 OOM killer。
- 对比旧版同 geometry 的 transfer timing，至少 5 次；记录真实 allocated/leased/wasted
  host bytes。若明显退化，先定位，不能靠删安全检查或改 benchmark 条件掩盖。
- 更新 `README.md` 与 `docs/optimization-report.md` 现有 swap 配置/内存小节；保留历史
  性能记录及其条件，不把本轮容量改动写成吞吐提升。独立 review 一轮即可。

计划执行的命令（本轮未运行；新增测试文件与预算 CLI 接好后补入实际命令）：

```bash
uv run python -m compileall -q myvllm
uv run pytest tests/engine/hybrid_swap -q -m 'not gpu'
uv run pytest tests/engine/hybrid_swap -q
uv run pytest tests/engine/kv_cache -q -m 'not gpu'
uv run pytest tests/basic_correctness/test_qwen35_bringup.py -q -m 'not gpu'
uv run pytest tests/benchmarks/test_hybrid_swap_bench.py tests/benchmarks/test_serving_common.py tests/benchmarks/test_bench_serving.py -q
```

GPU/模型不可用的部分标为未验证，不拿 CPU fake-event 结果代替。

## 5. 完成标准与停止边界

完成只需要证明四件事：**总 pinned tensor storage 守预算、KV/GDN 可互借、恢复内容不变、
异步回收不出错**。不要求它解决历史 6.2 GiB RSS 的全部来源，也不要求性能提升。

若必须修改 kernel、prefix/swap 共存、请求执行语义或另写通用 allocator 才能继续，停下来
重新缩范围。V3-A 保持独立草案，不作为这份计划的依赖或附带任务。
