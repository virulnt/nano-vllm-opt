# nano-vllm-opt

基于 nano-vLLM，面向 RTX 4070 SUPER 12 GB 单卡上的 Qwen3.5-4B text-only 推理，围绕低比特量化、CUDA 算子融合与混合状态管理，降低解码延迟、重复前缀计算和抢占后的重算开销。

- **量化与 CUDA 融合**：compressed-tensors FP8 W8A8 权重、运行时 FP8 KV、GDN decode 前端融合与 producer 量化融合。
- **混合前缀复用**：ARC 管理可回收的 KV 前缀块，配合 GPU/CPU 两层 GDN state checkpoint，减少共享前缀的实际预填充。
- **混合状态抢占恢复**：KV 与 GDN state 作为同一 checkpoint 异步换出/换回，避免抢占后的重算。

```mermaid
flowchart TD
    REQ["请求进入"] --> EXEC

    subgraph L0["第 1 层：量化与 CUDA 计算优化"]
        direction TB

        EXEC["模型执行"]

        W8A8["W8A8 量化<br/>FP8 权重 + 动态 FP8 激活"]
        KVFP8["FP8 KV Cache<br/>按 token / KV head 保存缩放因子"]
        FUSION["CUDA 算子融合<br/>GDN 前端融合<br/>量化生成融合"]

        EXEC --> W8A8
        EXEC --> KVFP8
        W8A8 --> FUSION
        KVFP8 --> FUSION

        COMPUTE_RESULT["减少权重和 KV 显存占用<br/>提高可容纳的上下文和并发<br/>降低 Decode 延迟"]

        FUSION --> COMPUTE_RESULT
    end

    COMPUTE_RESULT --> PREFIX_LOOKUP

    subgraph L1["第 2 层：前缀缓存复用"]
        direction TB

        PREFIX_LOOKUP["查找可复用前缀"]

        KV_LOOKUP["Attention KV Cache<br/>按前缀哈希查找<br/>ARC 管理可回收缓存"]
        GDN_LOOKUP["GDN 状态<br/>查找可恢复的检查点"]

        PREFIX_LOOKUP --> KV_LOOKUP
        PREFIX_LOOKUP --> GDN_LOOKUP

        GPU_CP["GPU GDN 检查点"]
        CPU_CP["CPU Pinned Memory<br/>GDN 检查点"]

        GDN_LOOKUP --> GPU_CP
        GPU_CP -->|"GPU 中没有"| CPU_CP

        BOUNDARY["确定真正可以复用的位置<br/>KV 和 GDN 状态都必须存在"]

        KV_LOOKUP --> BOUNDARY
        GPU_CP --> BOUNDARY
        CPU_CP --> BOUNDARY

        REUSE["直接复用已有前缀<br/>减少重复 Prefill"]

        BOUNDARY --> REUSE
    end

    REUSE --> RUNNING["请求正常运行"]

    RUNNING -->|"GPU 显存不足"| PREEMPT

    subgraph L2["第 3 层：显存压力下的请求抢占"]
        direction TB

        PREEMPT["选择一个请求暂时让出 GPU"]
        FREEZE["记录当前 token 位置的完整状态"]

        KV_STATE["Attention 状态<br/>FP8 KV + 缩放因子"]
        GDN_STATE["GDN 状态<br/>卷积状态 + 循环状态"]

        SWAP_OUT["异步拷贝到 CPU"]
        SWAPPED["请求暂存在<br/>CPU Pinned Memory"]

        PREEMPT --> FREEZE
        FREEZE --> KV_STATE
        FREEZE --> GDN_STATE

        KV_STATE --> SWAP_OUT
        GDN_STATE --> SWAP_OUT

        SWAP_OUT --> SWAPPED
    end

    SWAPPED -->|"GPU 有空间后"| RESTORE_PLAN

    subgraph L3["第 4 层：恢复被抢占的请求"]
        direction TB

        RESTORE_PLAN["检查原来的 KV 块<br/>哪些还留在 GPU"]

        KV_HIT{"这个 KV 块<br/>还在 GPU 吗？"}

        REUSE_GPU["还在<br/>直接重新引用<br/>不需要 CPU → GPU 拷贝"]
        COPY_BACK["已经被覆盖<br/>重新申请 KV 块<br/>从 CPU 拷回"]

        GDN_RESTORE["从 CPU 恢复<br/>对应位置的 GDN 状态"]

        READY["KV 和 GDN 状态<br/>全部恢复完成"]

        CUDA_EVENT["CUDA Event 确认<br/>异步拷贝完成"]

        RESTORE_PLAN --> KV_HIT

        KV_HIT -->|"是"| REUSE_GPU
        KV_HIT -->|"否"| COPY_BACK

        RESTORE_PLAN --> GDN_RESTORE

        REUSE_GPU --> READY
        COPY_BACK --> READY
        GDN_RESTORE --> READY

        READY --> CUDA_EVENT
    end

    CUDA_EVENT --> RUNNING2["请求继续运行"]

    %% ===== 节点配色 =====

    classDef entry fill:#1f2937,stroke:#111827,color:#ffffff,stroke-width:2px;
    classDef compute fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a,stroke-width:1.5px;
    classDef prefix fill:#dcfce7,stroke:#22c55e,color:#14532d,stroke-width:1.5px;
    classDef preempt fill:#fef3c7,stroke:#f59e0b,color:#78350f,stroke-width:1.5px;
    classDef restore fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95,stroke-width:1.5px;
    classDef cpu fill:#f1f5f9,stroke:#64748b,color:#334155,stroke-width:1.5px;
    classDef decision fill:#fff7ed,stroke:#ea580c,color:#7c2d12,stroke-width:2px;
    classDef success fill:#ccfbf1,stroke:#14b8a6,color:#134e4a,stroke-width:2px;
    classDef danger fill:#fee2e2,stroke:#ef4444,color:#7f1d1d,stroke-width:1.5px;

    class REQ,RUNNING,RUNNING2 entry;

    class EXEC,W8A8,KVFP8,FUSION,COMPUTE_RESULT compute;

    class PREFIX_LOOKUP,KV_LOOKUP,GDN_LOOKUP,GPU_CP,BOUNDARY,REUSE prefix;
    class CPU_CP cpu;

    class PREEMPT,FREEZE,KV_STATE,GDN_STATE,SWAP_OUT preempt;
    class SWAPPED cpu;

    class RESTORE_PLAN,REUSE_GPU,GDN_RESTORE,READY,CUDA_EVENT restore;
    class KV_HIT decision;
    class COPY_BACK danger;

    %% ===== 子图配色 =====

    style L0 fill:#eff6ff,stroke:#93c5fd,stroke-width:2px
    style L1 fill:#f0fdf4,stroke:#86efac,stroke-width:2px
    style L2 fill:#fffbeb,stroke:#fcd34d,stroke-width:2px
    style L3 fill:#f5f3ff,stroke:#c4b5fd,stroke-width:2px

    %% ===== 连线重点 =====

    linkStyle default stroke:#64748b,stroke-width:1.5px
```

## 环境与运行

```bash
uv sync --extra dev

uv run python main.py                                                     # FP8 W8A8 + 运行时 FP8 KV（默认）
uv run python main.py --model "$HOME/huggingface/Qwen3.5-4B" --no-fp8-kv  # BF16 权重 + BF16 KV
```

实测环境：RTX 4070 SUPER 12 GB（driver 610.57.04）、CUDA 12.8、PyTorch 2.10.0+cu128、Triton 3.6.0。CLI 支持官方 BF16 权重与 compressed-tensors INT8/FP8 W8A8 产物，可搭配 BF16 KV 或运行时 FP8 KV，并沿用 `Config` 在 Qwen3.5 上的默认路径（下表）；vision tower、MTP、KV 驱逐与投机解码未接入该 CLI。历史表格与最新 Table 3 的执行模式分别在对应表注中说明。

各优化在 Qwen3.5 text-only 上默认开启，由 `Config` 按静态能力矩阵解析并记日志；显式传值优先，不满足前置条件时构建 `Config` 直接报错，不静默回退：

| 优化 | 开关 | 前置条件 |
| --- | --- | --- |
| CUDA graph 执行 | `enforce_eager`，默认 `None`：解析为 `False` | Qwen3.5 hybrid decode 仅对已捕获的精确 batch bucket 回放 CUDA graph；其余 batch eager 执行以避免 padding 行改写 GDN state。capture 持有 FLA 所读的 `cu_seqlens_q` 直到 graph 销毁；CPU checkpoint 层与 `hybrid_swap` 可与 graph 共存：异步传输排在 capture 之外，restore 经 compute-stream event dependency 保证可见性。显式 `True` 可强制 eager |
| GDN decode 前端融合 | `gdn_decode_frontend_backend`，默认 `"auto"`：Qwen3.5 text-only、TP=1、BF16 且几何匹配时解析为 `"cuda"`，否则 `"unfused"` | 显式 `"cuda"` 不满足条件时报错；要求 sm_89；与 unfused 路径逐位一致 |
| producer 量化融合 | `w8a8_producer_fusion=True`（默认）与 `operator_backend="cutlass"`（默认，FP8 producer 解析为 `"cuda"`） | 需要 `quantization="w8a8_fp8"` 产物；GDN 归一化门控与 attention 输出门控直接产出 FP8 per-token 量化，跳过中间 BF16 |
| 混合前缀复用 | `enable_prefix_cache=True`（默认）；GPU 层 `hybrid_state_cache_slots` / `hybrid_state_cache_interval` | KV 前缀命中被夹紧到已有 GDN checkpoint 的边界；命中边界没有 checkpoint 时先在该处播种，下一次同前缀请求才命中 |
| GDN checkpoint 的 CPU 层 | `hybrid_state_host_bytes`，默认 `None`：Qwen3.5 且 `enable_prefix_cache=True` 时解析为 2 GiB，否则 0 | 显式正数不满足前置条件时报错；按内容哈希寻址，与 `hybrid_swap` 的请求快照池互不借用 |
| 混合状态抢占恢复 | `preemption_recovery`，默认 `"auto"`：Qwen3.5 时解析为 `"hybrid_swap"`（`hybrid_swap_host_bytes` 默认 2 GiB），否则 `"recompute"` | 只在抢占发生时动作；与 prefix cache 正交：换出保留内容哈希、共享块照拷；换回复用仍驻留的同内容块，整段命中的 chunk 跳过 H2D，部分命中 chunk 仍搬到 staging、只 scatter 被覆盖的块；GDN state 从快照精确恢复 |

## 实测结果

表 A 来自历史冻结批次 `20260910-fp8-readme-v2`。表 1、表 2 是 `20260912-default-cudagraph-r3` 的 CUDA-graph exploratory 观测：虽完整落盘，但未通过实际 KV 容量可比性门禁，按用户要求保留数值，不能作为公平性能 headline。下方 Table 3 是单独完成的 CUDA-graph targeted pilot；三者不能混作同一 confirmation 批次。

| 表 | 内容 | 固定负载 |
| --- | --- | --- |
| 表 1 | CUDA 融合消融 | 1024 输入 / 256 输出 token；并发 1 和 8；四种配置各 5 组成对 |
| 表 2 | 混合前缀复用 | 2304 token 请求（2048 共享前缀 + 256 唯一尾部）；0.5 请求/秒；3 个 seed × 720 秒 |
| 表 3 | 混合状态抢占恢复 | 两个请求的 8192 / 32 token 固定 trace；5 组成对 |
| 表 A | 量化取舍 | KV 容量 3 次构建、TPOT 5 组成对、完整 WikiText-2 困惑度 |

指标口径：TTFT 为请求到达到首个输出 token 的时间；表 1、表 A 的 TPOT 是稳态 TPOT（只统计全部序列已出首字、且本步没有混入其它序列预填充的 token 间隔均值），表 2 的 TPOT 是请求级 TPOT（单个请求首末 token 的平均间隔）；成对降幅 / 比值先在每组内对同组基线算，再取各组中位数。所有数字只代表该硬件与负载，不能与其它批次混算。

### 表 1：CUDA 融合消融（r3 exploratory，容量不公平）

固定 FP8 W8A8 + FP8 KV，关闭前缀缓存；绝对值为五组中位数。

| GDN 前端融合 | producer 融合 | 稳态 TPOT，并发 1（ms/token）↓ | 稳态 TPOT，并发 8（ms/token）↓ | 并发 8 成对降幅 ↑ |
| --- | --- | ---: | ---: | ---: |
| ❌ | ❌ | 30.060 | 36.827 | — |
| ✅ | ❌ | 27.043 | 27.365 | 24.42% |
| ❌ | ✅ | 28.440 | 34.660 | 5.11% |
| ✅ | ✅ | 25.090 | 25.681 | **30.70%** |

两种融合同时打开时，并发 8 的稳态 TPOT 比全关基线成对中位降低 **30.70%**。

### 表 2：混合前缀复用（r3 exploratory，容量不公平）

三种配置使用同一条确定性到达 trace：6 篇 2048 token 共享文档、256 token 唯一尾部、检查点间隔 512、GPU 检查点槽位 2、CPU 检查点层 2 GiB。`gpu_only` 只有 GPU 检查点池，`host_sync` / `host_async` 加 CPU 检查点层，分别同步或异步恢复。

SLO 为 **TTFT ≤ 500 ms 且请求级 TPOT ≤ 30 ms**；超时和未完成的请求计为未达标、留在分母。达标吞吐 = 达标请求数 / 总测量时长（3 × 720 s）。seed `20260921` 的 `host_sync/host_async` 实际 KV blocks 为 `12949/12959`，不满足两臂容量可比门禁；以下是按用户要求保留的原始聚合，不是公平性能结论。

| 配置 | 实际预填充 token/请求 ↓ | TTFT p50 / p99（ms）↓ | 请求级 TPOT p50 / p99（ms/token）↓ | SLO 达标 / 总请求 ↑ | 达标吞吐（请求/秒）↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpu_only` | 2304.0 | 371.0 / 762.0 | 28.25 / 35.81 | 680 / 1009 | 0.340 |
| `host_async` | 256.0 | 88.3 / 136.6 | 25.25 / 27.09 | 1009 / 1009 | **0.504** |

CPU 检查点把实际预填充从 2304 降到 256 token/请求，达标吞吐从 0.340 升到 0.504 请求/秒（**+48.4%**）。`host_async` 全部请求达标，达标吞吐已被 0.5 请求/秒的负载封顶，+48.4% 的含义是 `gpu_only` 有 32.6% 的请求违约而 `host_async` 零违约；只测了一个负载点，不是最大可持续容量。

### 表 3：混合状态抢占恢复（CUDA-graph targeted pilot）

这是本地 `20260912-default-cudagraph-r6` 的针对性 Table 3 pilot，不是全项 confirmation，不能据此更新其它表或宣称整批 README 结果。固定 FP8 栈、`enforce_eager=false`、`TORCH_COMPILE_DISABLE=0`、`max_num_batched_tokens=4096`、GPU 显存利用率 0.85、2 GiB 换出主机预算；为使 recovery 对照公平，三臂显式固定为 12000 个实际 KV blocks。三档均关闭前缀缓存。`no_preempt` 为不注入抢占的参照；`recompute` 抢占后释放状态、重新预填充；`hybrid_swap` 把 KV 与 GDN 状态作为同一 checkpoint 换出到主机、恢复时换回。抢占恢复停顿指从指定的解码期抢占触发到恢复后吐出下一个 token 的时间；重算量和总耗时覆盖整条 trace（预填充期和解码期各一次抢占）。所有五组样本都通过事件契约并与同组 `no_preempt` 逐 token 一致。

| 恢复策略 | 抢占恢复停顿（秒）↓ | 额外重算 token ↓ | trace 总耗时（秒）↓ |
| --- | ---: | ---: | ---: |
| `no_preempt` | — | 0 | 3.019 |
| `recompute` | 1.2594 | 12302 | 4.725 |
| `hybrid_swap` | 0.0675 | 0 | 3.064 |

逐组比值 `recompute 停顿 / hybrid_swap 停顿` 的中位数为 **18.65×**（范围 18.50–19.01×），`hybrid_swap` 零额外重算 token。阻塞式恢复只作诊断：其停顿中位数为 38.9 ms，低于异步路径的 67.5 ms；异步没有跑赢阻塞，负结果保留。抢占由 harness 显式注入，不代表自然负载下的抢占频率。

### 表 A：量化取舍

三条精度路径以同一子协议的 BF16 路径为基线（括号内为相对 BF16 的比值）。困惑度是 WikiText-2 raw test 全部 297,192 个计分 token / 578 个窗口的累计 NLL，经运行时 KV 缓存路径计算，FP8 KV 的量化误差会体现在这一列。

| 精度路径 | 权重显存（GiB）↓ | KV 容量（token）↑ | 稳态 TPOT，并发 1（ms/token） | 稳态 TPOT，并发 8（ms/token） | WikiText-2 PPL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bf16_fp16kv` | 7.83 | 41216 | 25.663 | 31.979 | 8.5065 |
| `w8a8_fp16kv` | 4.51 (0.58×) | 148224 (3.60×) | 28.501 (1.12×) | 34.947 (1.08×) | 8.5510 (1.01×) |
| `w8a8_fp8kv` | 4.51 (0.58×) | 292128 (7.09×) | 30.030 (1.19×) | 36.141 (1.13×) | 8.5586 (1.01×) |

W8A8 + FP8 KV 用单请求延迟上升 19% 换来权重显存 0.58× 和 KV 容量 7.09×，困惑度只上升 1%。第三行同时改变了 KV 数据类型、attention 后端和 block size，只能解释为整条路径的取舍，不是 FP8 KV 单独的因果效应。

## 复现

`benchmark/workload.json` 是四张表的最小复现配置（每表 1 组、表 2 单 seed 跑 120 秒、困惑度只取前 20000 token，本卡约 20 分钟），用于验证流程和数量级；正式组数、seed 数和时长见上表。样本不足时 render 会在表格下方列出提示。

```bash
# 跑四张表；加 --tables table1 只跑表 1（表名：table1 table2 table3 tableA_tpot tableA_capacity tableA_ppl）
uv run python -m benchmark.experiments pilot --config benchmark/workload.json --out data/readme-fp8/quick

# 从落盘结果生成表格，不加载模型
uv run python -m benchmark.experiments render --batch data/readme-fp8/quick --phase pilot
```

测量逻辑在本地保留的 `tests/` 目录里，还需要模型与 WikiText-2 原文，新 clone 不能直接跑。正式批次另经 `correctness` 门禁与带源码 / 模型指纹的 `confirmation`，其原始结果与完整优化报告未随本仓库发布。
