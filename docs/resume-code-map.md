# 简历条目 ↔ 代码落点对照表

> 用途：把 `project-design-report.md` 第九节的四条简历表述，逐条落到仓库里
> 真正能被追问的文件上。只列**撑得住追问的核心文件**，配套脚本另列一行。
> 数字、口径与结论一律引用 `superpowers/results/` 下的结果文档，不在此复制。

## 条目 1：W8A8 + INT8 分页 KV 端到端量化推理

| 文件 | 角色 |
| --- | --- |
| `myvllm/quant/compressed_tensors.py` | 量化产物严格加载：`pack-quantized` 布局无损变换，缺字段直接失败而非静默降级 |
| `myvllm/kernels/triton_int8_gemm.py` | INT8 矩阵乘本体；autotune 的键按 M 分桶，把配置扫描次数钉死为有界 |
| `operators/fused_quant/triton/kernel.py` | 激活在线量化，与上游算子做生产端融合 |
| `myvllm/engine/kv_layout.py` | KV 物理布局：payload 与 scale/zero 按同一（层，块）索引绑定；`kv_block_bytes` 供显存预算的除法 |
| `myvllm/kernels/store_kvcache_int8.py` | 生产端融合核：逐 token 逐 KV 头 asymmetric 量化 + 分页散写，一次核完成 |

配套（数字出处）：`benchmarks/perf_matrix.py`、`benchmarks/needle_probe.py`、
`scripts/eval_recovery.py`。

证据：`superpowers/results/2026-07-24-w8a8-kvint8-benchmark.md`、
`superpowers/results/2026-07-25-stage1-2-completion.md`。

## 条目 2：融合 INT8 分页注意力（核心卖点）

| 文件 | 角色 |
| --- | --- |
| `operators/attention/triton/paged_decode_int8.py` | 丙档解码核：tile 内完成回读、反量化、在线 softmax 与 PV 累加 |
| `operators/attention/triton/prefill.py` | 丙档变长预填充核 `paged_prefill_int8_triton`；INT8 路径的最佳 tile 与线程束数与原精度路径不同，故有独立启动配置 |
| `myvllm/engine/kv_backend.py` | 路径裁决：全新预填充走原精度，解码与前缀/分块预填充命中才回读 INT8 |
| `myvllm/kernels/dequant_kv.py` | 乙档：独立反量化成完整临时张量再调既有核，即融合核要打败的对象 |
| `benchmarks/dequant_backend.py` | 乙档的引擎侧注入点，只挂评测、不进 `build_kv_backend`，主路径无对应开关 |

配套（数字出处）：`benchmarks/kv_decode_kernel_bench.py`、
`benchmarks/kv_cache_kernel_bench.py`、`benchmarks/kv_engine_scan.py`、
`benchmarks/bandwidth.py`（字节账）。

证据：`superpowers/results/2026-07-25-stage1-2-completion.md` 第三、四节。

## 条目 3：前缀复用的 INT8 适配与验证

本条**无引擎代码增量**——哈希链、引用计数、空闲队列、块级命中全部是
nano-vLLM 原有能力，简历只认领验证与量化两件事，核心落点因此是测试与基准。

| 文件 | 角色 |
| --- | --- |
| `tests/benchmarks/test_prefix_reuse_int8.py` | 引擎级主判据：命中后读 INT8 与全新预填充读原精度的全位置 logits 对拍 |
| `tests/engine/kv_cache/test_block_manager_prefix.py` | 共享、空闲队列复活、池紧张时静默退化三组生命周期断言 |
| `benchmarks/prefix_ttft.py` | 冷/热首字延迟表，同时记录实际命中块数以防把退化读成收益 |
| `myvllm/engine/block_manager.py` | 机制本体，属上游既有实现，只读不认领 |

证据：`superpowers/results/2026-07-25-stage3-prefix-reuse.md`。

## 条目 4：块级固定预算 KV 驱逐

| 文件 | 角色 |
| --- | --- |
| `myvllm/engine/eviction.py` | `PagedEvictionRunner`：两阶段触发、保护规则优先于预算、范数比与最旧两套受害者选择 |
| `myvllm/kernels/store_kvcache_int8.py` | **「量化感知」的实质**：量化前顺带把范数比原子累加进 `score_sum[物理块]`，驱逐决策因此零反量化、零额外显存读 |
| `myvllm/engine/block_manager.py` 的 `evict` | 块表移除 + 引用计数递减 + 归零才真回收，共享块解引用与独占块回收分列可测 |
| `myvllm/engine/sequence.py` | `retained_tokens` 贯穿改造，驱动槽位、块数与解码上下文长度——回归半径最大的一处 |
| `myvllm/engine/model_runner.py` | `prepare_decode` 按保留长度截断，旋转位置编码保持真实序号 |
| `myvllm/config.py` | 驱逐旋钮与约束断言（仅 INT8 KV、非投机、张量并行度 1） |

配套（数字出处）：`benchmarks/eviction_matrix.py`、`benchmarks/eviction_overhead.py`。

证据：`superpowers/results/2026-07-25-stage4-paged-eviction.md`。

## 面试指法

- 条目 1 指 `kv_layout.py` 与 `compressed_tensors.py`——一个讲存储布局的不变式，
  一个讲产物协议的严格性；
- 条目 2 指 `operators/attention/triton/paged_decode_int8.py` 与 `myvllm/kernels/dequant_kv.py`
  的**对照关系**：没有乙档，
  「融合」的收益就无从归因；
- 条目 4 指 `store_kvcache_int8.py` 里累加分数的那几行——把统计与量化合并进同一次
  显存读，是全项目最容易讲出彩的一处。
