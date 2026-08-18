# CuTe DSL FP8 GEMM 优化记录

本目录用 CuTe DSL（`nvidia-cutlass-dsl==4.6.1`）重写了 W8A8 FP8 GEMM：

```text
out[M, N] = (a[M, K] @ b[N, K]^T) * a_scale[M, None] * b_scale[None, N]
a, b: float8_e4m3fn，K 连续；scale: FP32 逐行 / 逐通道；out: BF16 / FP16
```

对照对象是当时生产路径的 CUTLASS 2.x 实现 `operators/gemm/fp8/cutlass/fp8_gemm_cutlass.cu`
（Sm89 多级流水主循环 + EVT 融合 scale 的尾处理）。2026-11-06 起本实现是引擎默认的 FP8 GEMM，
CUTLASS 2.x 后端已删除；下文的门禁数字与复现命令记录的是删除前的逐点对照。

## 1. 结论

在 RTX 4070 SUPER（sm_89）上，用锁频加冷缓存的 ncu 口径，与生产 CUTLASS 逐点对比。形状取
Qwen3.5-4B 的 9 个投影 (N, K)，M 取 1 到 4096 共 15 档，合计 135 个点：

```text
geomean(cute / cutlass) = 0.956
最差                    = 1.040（gate_up M=32；用 15 次采样复测两轮，结果 0.988 / 0.991，属噪声）
超过 1.03 的点          = 1 / 135
```

每个点都走同一套分档（tile id 与 CUTLASS 一一对应），所以比的是 kernel 本身，不是分档表。

sm_120 的实测只覆盖 RTX 5090 + Qwen3.5-9B：第 9 节按本实现重定分档表，第 10 节是 sm_120 专用的
TMA + warp specialization 实现（`sm120.py`），现在 sm_120 上全部走它。

**代码现状（2026-11-07）：** 只保留两份实现，按架构命名：`sm80.py`（即下文的 v5，cp.async 多级流水 +
split-K，sm_89 默认）与 `sm120.py`（TMA，sm_120 默认）。第 4、5 节的 v1～v4 阅读版代码已删除，
下文按历史版本号叙述的过程与数字保留不变。

## 2. 测量口径

### 2.1 为什么不用 CUDA Event 计时

最早用 `tests/benchmarks/timing.py` 的 CUDA Event 计时加冷 L2 刷写。小 M 时这个口径够用，
大 M 时噪声远大于要分辨的差异。同一份 CUTLASS kernel（gdn_in_proj_qkvz，M=4096）连测三轮：

```text
2525.5 us -> 1785.3 us -> 2673.7 us
```

当时 GPU 空闲频率是 810 MHz，最高 3150 MHz，计时结果跟着动态调频与温度漂。哪怕把两个
后端逐样本交替（ABAB…）来抵消顺序偏差，比值仍然在 0.89 到 1.46 之间乱跳。

### 2.2 门禁口径

```bash
ncu --profile-from-start off --clock-control base --cache-control all \
    --metrics gpu__time_duration.sum -k "regex:Kernel2|kernel_cutlass" ...
```

- `--clock-control base`：锁基础频率，消掉调频；
- `--cache-control all`：每次 kernel 前清缓存，相当于冷 L2（decode 时权重逐层流过，L2 留不住上一层）；
- 先把所有形状预热、编译完，`cudaProfilerStart` 之后才开始采集，编译和首次加载不进统计；
- 每个点 CUTLASS 与 CuTe 在同一进程里交替跑 3 次，各取中位数；
- 门槛：`cute / cutlass <= 1.03`。

锁频下测出的绝对值比默认频率慢，所以只看比值。脚本与结果在本地 `data/cute-fp8-gemm/`
（`ncu_gate.py`、`sweep.py`、`gate-sm89-ncu.json`、manifest）。

## 3. 起点

接手时的版本是单级流水、教学性质的实现：128x128x64 固定 tile，cp.async → 等待 → ldmatrix →
mma 串行执行，只接受 M/N 为 128 的倍数、K 为 64 的倍数。它没有和 CUTLASS 对比过，本记录也
不给它编号，第一个有门禁数字的版本是 v2。

## 4. 优化过程

每一步都按「现象 → 证据 → 改动 → 结果」记录，失败的尝试也保留。

### v1：多级流水主循环 + 动态形状入口

结构参考 CUTLASS 4.6.1 的 CuTe DSL 示例 `ampere/kernel/dense_gemm/tensorop_gemm.py`：

```text
gmem --cp.async 16 B--> smem[stages] --ldmatrix--> rmem[2 个 k-block] --mma.sync m16n8k32--> FP32 acc
acc * a_scale * b_scale --> BF16/FP16 --swizzle smem--> 16 B 合并写回
```

- **编译次数**：入口改为传裸指针加 `Int32` 形状。M/N/K 都是运行时参数，同一 tile 只编译一次。
  原版用 DLPack 按形状特化，每个新形状都要重新编译。
- **边界处理**：M/N 尾块按行生成谓词；K 不整除 BK 时，把余数放进第一个 k-tile（坐标整体左移），
  主循环里不再判断 K 边界。
- **tile 配置**：7 个 tile id 与 CUTLASS 同名，CTA tile 与流水级数沿用 CUTLASS 的配置，分档函数逐条移植。
- **smem 布局**：A/B 每行 BK 字节，按 16 B 块做 XOR swizzle（行宽 128 B 用 `Swizzle<3,4,3>`，
  64 B 用 `Swizzle<2,4,3>`），使 cp.async 写入与 ldmatrix 读取都没有 bank 冲突。FP8 用的是
  b16 ldmatrix：它搬的只是位模式，一个 4 B 寄存器正好装 K 方向连续的 4 个 FP8。

**第一个修正：无条件清零 smem。** 预取前把所有 stage 都清零，小问题上白白多出一次全 CTA 写和
barrier。实际只有 K 余数列需要清零：它们参与每个输出的点积，未初始化的 FP8 位模式可能是 NaN。
M/N 越界行不需要清零，因为 MMA 输出第 i 行只依赖 A 的第 i 行，而越界的输出本来就不写回。
改成只在 `residue != 0` 时清零 stage 0 之后，gdn_in_proj_ba（N=64、M=64）的 kernel 时长
是 9.12 us，CUTLASS 是 9.15 us。

### 中间三次尝试（都没有降低指令数）

大 M 时 CuTe 的指令数比 CUTLASS 多 10%（n8k 档，M=4096：82.47M 对 74.59M）。下面三个猜测都试过：

| 尝试 | 指令数 | 判断 |
| --- | --- | --- |
| 去掉 scale 乘法（只做诊断） | 79.49M | 尾处理只占约 3M，不是主因 |
| scale 按 (行, 列) 偏移在编译期去重 | 82.46M | ptxas 已经做了公共子表达式消除 |
| 主循环按 stage 静态展开 | 82.39M | 读写 stage 号变成常量，但地址计算没少 |
| 「整块无谓词 / 边界有谓词」双路径 | 84.71M，240 寄存器 | 更差，原因在 v4 |

后三项保留在代码里：它们不变慢，展开后的结构也是后面几步的基础。双路径在 v4 去掉了。

### v2：第一次锁频门禁

```text
geomean 1.051，最差 1.154，超过 1.03 的点 71 / 135
```

不过线的点分两类：小问题固定慢约 1 us；128x128 档在大 M 上慢 11–15%。

### v3：scale 预取进 smem + cp.async 分散到各 k-block

**现象 1：小问题固定慢约 1 us。** scale 到尾处理阶段才从全局内存读，冷缓存下这次 DRAM 延迟
完全暴露。

**改动 1。** prologue 里用 4 B 的 cp.async 把本 CTA 的 BM 个行 scale 和 BN 个列 scale 搬进单独的
smem 区，与第一个 k-tile 同组提交。尾处理只读 smem，这段 DRAM 延迟就藏在主循环里了。scale 区
不与主循环 smem 共用，因为尾处理往 sC 写的时候还要读它。

**现象 2：大 M 时 short scoreboard stall 是 CUTLASS 的 8 倍**（10510 对 1254），MIO throttle 和
LG throttle 也偏高。原因是下一个 k-tile 的 cp.async 在第一个 k-block 一次性全部发出，占满了
MIO 队列，ldmatrix 只能排在后面。

**改动 2。** 和 CUTLASS 2.x 的多级流水一样，把这些搬运按行轮转分散到各个 k-block 里，与
ldmatrix、mma 交错发射。最后一个 k-block 发完之后才提交 group，所以 `wait_group` 的计数不变。

```text
geomean 1.039，最差 1.143，超过 1.03 的点 58 / 135
```

### v4：整除特化 + 只保留一条谓词路径

**证据。** 对 128x128 档（M=2048，N=2560，K=9216）做了 SASS 级的 ncu 采样，与 CUTLASS 对比执行指令：

```text
                 CUTLASS      CuTe
LDGSTS          1,515,520   2,941,440   <- 正好 2 倍
S2R                 7,680     189,440   <- 每个 warp 每个 k-tile 重读一次 tid
IADD3           2,600,960   6,193,920
```

按数据量算，LDGSTS 的理论条数是 `1280 warp * 144 k-tile * 8 = 1,474,560`，CUTLASS 正好是这个数。
CuTe 的静态 SASS 里 LDGSTS 只有 136 条，与预期一致，但执行条数翻了倍。原因是 ptxas 把
`if full_tile: 无谓词拷贝 else: 带谓词拷贝` 合成了两组互斥谓词（`@P5` / `@!P5`），两边的地址
计算和 cp.async 都占发射槽。ncu 的 Instructions Executed 会把谓词为假的指令也算进去。

**改动。**

- **整除特化**（`even=True`）：调用方保证 M % BM == 0、N % BN == 0、K % BK == 0 时，kernel 不生成
  任何谓词，尾处理也直接整块写回；
- **通用版本**：只走一条带谓词的路径，越界行由 cp.async 的 src-size=0 形式跳过；
- 编译缓存的 key 加入「是否整除」，两种版本各编译一次。测试里校验了同一 tile 下两条路径的输出
  逐位一致（行之间相互独立，分块与累加顺序相同）。

```text
geomean 0.967，最差 1.051，超过 1.03 的点 25 / 135
```

小问题这一类全部过线：之前那约 1 us 也有一部分来自双路径谓词。剩下的 25 个点全是 128x128 档，
M >= 1024，慢 3.3–5.1%。

### v5：128x128 档改用 8 个 warp

**证据。** 同一个点再采样一次：总 stall 采样比 CUTLASS 多 4.7%，S2R 仍是每个 k-tile 一次，
寄存器 235 个/线程。128x128x64 五级流水要用 80 KB smem，一个 SM 只能驻留一个 CTA，所以每个 SM
只有 4 个 warp，每个调度器 1 个。寄存器压力迫使 ptxas 每个 k-tile 重算 ldmatrix 地址，而这段
延迟没有别的 warp 帮忙掩盖。对比之下，256x128 档（8 个 warp）在同样的大 M 上已经和 CUTLASS 持平。

**扫描。** tile 不必照抄 CUTLASS。在 7 个大 M 形状上用 ncu 扫了几种候选（比值相对 CUTLASS）：

```text
配置 (BM,BN,BK,stages,warp 排布)     geomean   最差
128,128,64,5, 2x2 (4 warp, 原配置)      1.041   1.049
128,128,64,5, 2x4 (8 warp)              0.991   1.002   <- 采用
128,128,64,4, 2x4 (8 warp)              1.010   1.019
128,128,128,3, 2x2                      1.020   1.032
256,128,64,3, 4x2                       1.193   1.885   （N 很窄时 CTA 太少）
128,256,64,3, 2x4                       1.192   1.882
```

**改动。** vllm_n4k / vllm_big / vllm_n4k_streamk 三档改成 128x128x64、5 级、2x4 个 warp（warp tile
64x32）。改完再测同一个点：

```text
                    CUTLASS      CuTe
寄存器/线程            230         126
S2R                  7,680      10,240
总指令数        40,611,840  35,909,120
```

```text
geomean 0.956，最差 1.040，超过 1.03 的点 1 / 135（该点复测为噪声）
```

## 5. 最终结构

```text
kernel.py   共用 Torch 入口：输入校验、tile 分档、整除判定、按版本隔离的编译缓存，
            传裸指针在当前 stream 上发射；sm_120 默认选 sm120，其余设备选 sm80
sm80.py     原 v5：sm_89 上调到最后的 cp.async 版本加确定性 split-K（段数是编译期常量），完整计算管线：
            阶段 1  CTA 视图，K 余数左移到第一个 k-tile
            阶段 2  prologue：scale 与前 stages-1 个 k-tile 的 cp.async 预取
            阶段 3  MMA 片段与 ldmatrix 视图
            阶段 4  主循环：按 stages 静态展开，cp.async 分散到 k-block，寄存器双缓冲
            阶段 5  寄存器内融合 scale，乘法顺序 (acc * a_scale) * b_scale 与 EVT 树相同；
                    splits > 1 时先经 workspace 按固定段序归约
            阶段 6  swizzle smem 暂存后 16 B 合并写回
sm120.py    sm_120 专用：TMA 搬运 + mbarrier 流水 + 1 个生产 warp，stmatrix + TMA store 尾处理（第 10 节）
```

当前约束：K % 16 == 0、N % 8 == 0、a/b 首地址与行距 16 B 对齐；形状与步长都用 32 位索引。
每个 (版本, tile, 输出 dtype, 是否整除, 架构, 段数) 首次编译必须在 CUDA graph capture 之外完成。

### 5.1 阅读版（已删除）

v1～v4 曾各自保留为一份完整的阅读版（v1～v2 合并、v3、v4、v5 依次只改一处），用于逐版对照第 4 节的
每一步改动；2026-11-07 收敛为两份实现时删除，副本在仓库之外保存。它们是按优化记录从最终实现
重建的，不是当时的源码快照，第 4 节的性能数字也不是这些重建文件的复测结果。

## 6. 未完成与风险

- **sm_120 只实测了 RTX 5090 + 9B 形状。** 第 9 节的分档表只覆盖 Qwen3.5-9B 的 7 个投影、M<=2048；
  RTX PRO 6000 与其它形状仍走从 CUTLASS 移植的分档，没有在本实现上实测。
- **sm120 在个别 decode 小 kernel 上仍慢于 sm80。** TMA 版每次 launch 有约 0.2–0.45 us 的固定开销
  （mbarrier 初始化、首条 TMA 取描述符）。sm_120 全走 sm120 后，N=1024 的 M=120/128 慢约 7%、M=1 慢约 4%，
  其余个别点慢 1–2%（第 10.6 节）；这些点是有意接受的。容器没有性能计数器权限，固定开销的成因只由
  计时与 SASS 推断，未用 ncu 证实。
- **编译期警告。** 尾处理的 scale 乘法用 `range_constexpr` 静态展开（大 tile 64 或 128 次迭代），
  DSL 会给出 `DSLOptimizationWarning`。这是有意的：去重后的 scale 下标是编译期的 Python 字典查找，
  只能静态展开，代价是首次编译稍慢。
- **尾处理的 smem bank 冲突已修复（2026-11-07）。** 原因是 sC 的 swizzle 按 16 位元素数写成
  `Swizzle<cb,3,cb>`，而 DSL 的指针 swizzle 按字节地址计算（与 FP8 操作数的 `Swizzle<3,4,3>` 同口径），
  只异或到行号的高 2 位，r 与 r + 4 行落在同一组 bank。改为 `Swizzle<cb,4,cb>` 后，sm_89 上 M=2048、
  N=K=4096 的 5 个档（m32 / wide / m64n64 / vllm_big / vllm_n8k）shared 读写冲突都从 131072 降到 0
  （ncu `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`）。
- **只覆盖了 4B 的形状。** 门禁只覆盖 Qwen3.5-4B 的 9 个投影；9B / 27B 的形状没跑。

## 7. 复现

```bash
# 正确性（本地 tests/ 不入库）：默认入口 + sm80 / sm120 各自的 split-K、全部 tile、短 K / 流水环绕 / 尾块 /
# 整除、特殊数值、FP16 stream / graph；sm120 用例只在 SM120 设备上跑
uv run --with ninja pytest tests/kernels/test_fp8_gemm_cute.py tests/kernels/test_fp8_gemm.py -q

# 性能门禁（在仓库根目录跑；参数依次为层名、M 列表、结果 JSON，空串表示全部）
.venv/bin/python data/cute-fp8-gemm/ncu_gate.py "" "" /tmp/gate.json
GATE_R=15 .venv/bin/python data/cute-fp8-gemm/ncu_gate.py gate_up_proj 16,32,48

# tile 扫描：候选配置 JSON 与形状列表
.venv/bin/python data/cute-fp8-gemm/sweep.py '{"w8":[128,128,64,5,2,4]}' '[[2048,2560,9216]]'

# 看 SASS
CUTE_DSL_KEEP=sass,ptx CUTE_DSL_DUMP_DIR=/tmp/dump python your_script.py
```

## 8. 配合 ncu 阅读与继续优化

只读各版代码能看懂「改了什么」，不能说明「为什么该改这里」。继续优化时应走完这条链：

```text
正确性通过
 -> 稳定计时，确认哪些形状确实慢
 -> 用 ncu 定位瓶颈类别
 -> 对照代码提出一个可验证的假设
 -> 一次只改一个因素
 -> 用相同口径复测耗时与相关指标
 -> 回跑正确性与全部形状，检查是否把别的档位改慢
```

不需要一开始就读 SASS。先会看 section、建立假设和做对照；只有汇总指标不能解释剩余差距时，
才下钻到指令。下面按本项目的版本演进说明具体做法。

### 8.1 先分清三个问题

- **引擎究竟慢在哪里？** 用端到端计时或 nsys 看 kernel 占比、CPU 提交和 GPU 空洞。
  kernel 内部不慢但两次 launch 之间空很久，不是 ncu 能独立解决的问题。
- **这个 GEMM 是否真的更慢？** 先只采 `gpu__time_duration.sum`，用第 2 节的同进程交替、冷缓存、
  锁基础频率口径，按形状看比值，不先采所有计数器。
- **这个 GEMM 为什么更慢？** 从慢点里选一个代表形状，只对它采详细 section。
  不要一开始对全部 135 点开全量采集：成本高，输出也很难读。

CUDA Event 并不是普遍不可信；这里记录的是该机器、该实验中动态调频与温度造成的漂移。
同样，锁频、清缓存后的 ncu 耗时用于受控对照，不等于真实服务中的绝对延迟；换硬件、热缓存、
并发任务或 workload，都需要重新建立测量条件。

### 8.2 第一次打开报告看什么

按下面顺序看，不要看到一个高百分比就立即改代码。

1. **`LaunchStats`：两边真的在做同一件事吗？**
   核对 grid、block、动态 / 静态共享内存、每线程寄存器。确认形状、dtype、tile、整除路径和
   光栅化方式。CuTe DSL 与 CUTLASS 的 kernel 名称不同，不能只按名字猜对应关系。
2. **`SpeedOfLight`：主要接近哪种资源上限？**
   看计算、Tensor Core 与内存相关吞吐。`Memory Throughput` 是汇总信号，不可直接当成
   DRAM 带宽；继续看 DRAM、L2、L1/shared 的分项。两类吞吐都不高可能是延迟、指令发射、
   CTA 数量不足或依赖链，并不自动等于「应该增大 tile」。不要把固定百分比当成硬性分类门槛。
3. **`Occupancy`：可驻留多少 warp，真正受什么限制？**
   区分理论 occupancy、实际 active warps，以及寄存器、smem、线程数等 block limit。
   小 grid 或最后一波不满也会降低实际值。occupancy 是解释线索，不是越高越好的优化目标。
4. **`SchedulerStats` / `WarpStateStats`：调度器有可发射的 warp 吗？**
   同时看 active、eligible、issued warp 与 stall。active warp 多，不代表随时有就绪 warp；
   如果调度器已经稳定发射，某个 stall 占比高也不一定是主要问题。
5. **`MemoryWorkloadAnalysis` / `InstructionStats`：再验证具体猜测。**
   前者看事务、带宽和 shared bank 冲突；后者看指令构成。最后才用 `SourceCounters` / Source
   页把热点对应到 SASS 与相关源代码。源码映射取决于编译时是否保留对应信息。

本项目里常见的 stall 该这样理解：

| 线索 | 可以怀疑什么 | 还需要查什么 |
| --- | --- | --- |
| long scoreboard | 等待 L1TEX 路径的依赖结果 | 全局访存、local spill、缓存与访存指令位置 |
| short scoreboard | 等待较短的 MIO 路径依赖 | shared / ldmatrix 等生产者与消费者 |
| MIO throttle | MIO 相关指令队列压力 | 是否集中发射、能否与计算交错 |
| LG throttle | local / global 指令队列压力 | 指令数量、合并访存、是否存在 local 访问 |
| barrier | warp 在同步点等待 | 是否负载不均、搬运未完成、同步是否必要 |
| math pipe throttle | 目标执行管线（这里是 Tensor Core）忙，指令排队 | 管线利用率是否已接近该数据类型的实际峰值 |
| wait | 固定延迟的指令依赖（如连续 MMA 之间） | 相邻指令能否交错、寄存器双缓冲是否生效 |

这些是候选原因，不是一一对应的诊断公式。stall 采样不是耗时分解：不能把两次运行的原始样本数
直接当成时间比，更不能推导「这个 stall 减半，kernel 就快一倍」。比较时核对形状、工作量、
采样方式、单位与归一化分母，同时回到 kernel 总耗时和调度器的发射情况。

### 8.3 把指标与四版代码连起来

下面引用第 4 节的历史测量作为阅读线索；本次分版没有重新采集历史 v1～v4 的 stall / SASS
原始报告，重建版只在 8.4.1 的单个代表点上实测过，没有跑全形状门禁。找不到当时的原始报告时，
不能把转述的数字当作新的 profiling 证据。

**v1 → v2：先问「延迟暴露在哪里、搬运是否过于集中」。**

- 代码位置：阶段 2、阶段 4、阶段 5。
- 历史现象：小问题固定慢一段时间；大问题的 short scoreboard、MIO / LG throttle 偏高。
- 假设 A：scale 到尾处理才发起全局读取，这次延迟没有被主循环掩盖。
  因此把 scale 提前放进第一个异步 group，尾处理改读独立 smem 区。
- 假设 B：下一份 k-tile 的 cp.async 集中发射，与 ldmatrix 争用相关发射 / 队列资源。
  因此把搬运分散到 k-block，与 ldmatrix、MMA 交错。
- 验证：分别保留「只改 scale 预取」「只改分散搬运」的对照，再看两者组合；检查小问题与大问题
  的耗时、相关 stall 和发射情况。历史这一版同时加入两项，不能只凭组合结果声称各自贡献了多少。
- 正确性检查：scale 区不能与仍被尾处理使用的 sC 存储冲突；最后一个 k-block 之后才提交 group，
  空 group 与 `wait_group` 计数也必须对齐。不能为消除 barrier 指标而直接删除同步。

**v2 → v3：汇总指标解释不够时，查看执行了哪些冗余指令。**

- 代码位置：`even` 编译期分支、`_load_tile`、输出写回。
- 历史证据：在同一代表点中，CuTe 的 LDGSTS 执行数接近 CUTLASS 的两倍，同时地址计算更多。
  Source / SASS 中能看到整块与边界两条路径被编译成互斥谓词指令序列。
- 关键区别：warp 级 `Instructions Executed` 与线程级 `Predicated-On Thread Instructions Executed`
  不是同一口径。前者偏高，不能直接得出「DRAM 多搬了一倍」；要结合谓词、实际生效线程与
  内存事务判断。代码里写了 `if/else`，也不保证编译结果是只发射一条路径的跳转。
- 修改：整除情况单独编译，通用 kernel 只保留一条谓词路径。
- 验证：同一 tile、同一形状下，检查 LDGSTS / 地址计算相关指令与 kernel 耗时；同时校验整除
  特化和通用路径的输出逐位一致。缓存 key 需要区分整除路径，不能只改 kernel 而忘记入口。

**v3 → v4：把寄存器、驻留限制与调度器一起看。**

- 代码位置：`TILE_CONFIGS` 的三个 128x128 档；kernel 主体不变。
- 历史证据：该档 smem 限制了 CTA 驻留，4 warp 配置下每线程寄存器较多；SASS 中出现反复读取
  tid 的 S2R 及地址计算。改成 8 warp 后，历史记录中的每线程寄存器由 235 降到 126，
  S2R 执行数明显下降，代表点与全形状门禁也改善。
- 假设：更细的 warp 分工减少每线程持有的片段与寄存器压力，并提供更多 warp 来隐藏依赖延迟。
  这不是「occupancy 翻倍就一定更快」的定律；应查看实际驻留、eligible / issued warp、
  地址计算指令，以及新 warp 排布是否增加同步和尾处理成本。
- 注意：S2R 增多不等于发生寄存器 spill。若要声称 spill，需要另查 local load/store 与相应指标；
  也不能只凭寄存器数量断言 ptxas 的全部决策。
- 验证：固定 BM/BN/BK/stages，只改变 warp 排布；先测代表点，再回跑所有形状。
  窄 N、短 K、小 M 都可能因工作分配改变而退化，不能只测大方阵。

### 8.4 可复制的采集步骤

下面的命令 2026-11-05 在本机实测跑通（RTX 4070 SUPER，驱动 615.78.08，torch 2.10.0+cu128，
`nvidia-cutlass-dsl` 4.6.1，Nsight Compute 2025.1.0.0）；JIT 已缓存时每条约 5 s。结果见 8.4.1，
三份报告存在本地 `data/cute-fp8-gemm/`。

```bash
ncu --version
ncu --list-sections

# 第一步：只对 down_proj 的一个代表点（历史上 128x128 档的慢点），采吞吐、资源与驻留情况。
# ncu_points.py 先预热，再在 profiler 标记内交替调用 CUTLASS 与默认 v4。
ncu --profile-from-start off --clock-control base --cache-control all \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    -k 'regex:Kernel2|kernel_cutlass' \
    -o data/cute-fp8-gemm/profile-v4-summary \
    .venv/bin/python data/cute-fp8-gemm/ncu_points.py \
    '{"down_proj":[2560,9216]}' '[2048]' 3

# 第二步：只有前一步提示调度 / 依赖问题时，再采 warp 与指令信息。
ncu --profile-from-start off --clock-control base --cache-control all \
    --section SchedulerStats --section WarpStateStats --section InstructionStats \
    -k 'regex:Kernel2|kernel_cutlass' \
    -o data/cute-fp8-gemm/profile-v4-scheduler \
    .venv/bin/python data/cute-fp8-gemm/ncu_points.py \
    '{"down_proj":[2560,9216]}' '[2048]' 3

# 已保存的报告可导出原始指标；GUI 中可进一步对照同一形状的两个 kernel。
ncu --import data/cute-fp8-gemm/profile-v4-summary.ncu-rep --page raw --csv
```

怀疑内存事务 / bank 冲突时，把详细采集的 section 换成 `MemoryWorkloadAnalysis`；
需要定位具体指令与采样位置时用 `SourceCounters`，保存报告后在 GUI 的 Source 页切到 SASS。
每次使用新的报告名，不覆盖仍需保留的旧证据。换 ncu 版本或 GPU 后重新查询 section / metric；
如果名称过滤未命中，应先检查实际 kernel 名称，不要把「没采到」当成「没有这项开销」。

现有 `ncu_gate.py`、`ncu_points.py` 默认只调用最终版 v4，**不会自动遍历四个阅读版**。
对 v1～v3 做同条件诊断用本地 `data/cute-fp8-gemm/profile_version.py`，内容如下：

```python
import sys
from importlib import import_module

import torch
from operators.gemm.fp8.cutlass import fp8_gemm as baseline

version = sys.argv[1]  # v1 / v2 / v3 / v4
candidate = import_module(f"operators.gemm.fp8.cute.{version}").fp8_gemm
m, n, k = 2048, 2560, 9216
# 固定输入与顺序；切版本时不改变形状、输出 dtype 或随机种子。
torch.manual_seed(42)
a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
b = torch.randn((n, k), device="cuda").to(torch.float8_e4m3fn)
sa = torch.rand(m, device="cuda") * 0.02 + 0.001
sb = torch.rand(n, device="cuda") * 0.02 + 0.001

for _ in range(3):  # 完成 JIT，别把编译和首次加载采进去
    baseline(a, b, sa, sb)
    candidate(a, b, sa, sb)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(3):
    baseline(a, b, sa, sb)
    candidate(a, b, sa, sb)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
```

采集命令沿用上面的锁频、清缓存、section 与 kernel 过滤参数，只将最后的 Python 调用换成
`PYTHONPATH=$PWD .venv/bin/python data/cute-fp8-gemm/profile_version.py v2`（脚本不在仓库根目录，
要显式把根目录放进导入路径），输出报告名也写清版本。
这段示例只负责采集，不代替正确性测试或带 manifest 的正式门禁；重建版与历史版本的区别仍然存在。

### 8.4.1 实测样例：down_proj，M=2048

用上面三条命令采到的结果（锁基础频率、冷缓存，每个 kernel 3 次；Duration 三次之间差异 < 3%，
下表取第一次；DRAM 一行波动大，给三次的区间）：

```text
                               CUTLASS     CuTe v4     CuTe v2（重建版）
Duration                       925 us      922 us      1030 us
Registers / thread             230         126         226
Block size / grid              128 / 320   256 / 320   128 / 320
Block limit (regs / smem)      2 / 1       2 / 1       2 / 1
Achieved occupancy             8.3 %       16.7 %      8.3 %
Compute (SM) = tensor pipe     46.0 %      46.2 %      41.4 %
L2 throughput                  31.3 %      31.5 %      28.7 %
DRAM throughput（三次区间）    10–17 %     13–18 %     9–13 %
Instructions executed          40.6 M      35.9 M      未采
Warps active / eligible        0.97 / 0.10 2.05 / 0.11 未采   （每调度器每周期）
Issue active                   10.1 %      9.3 %       未采
主要 stall（每次发射平均）
  CUTLASS  math pipe 4.6, wait 3.7
  CuTe v4  math pipe 11.3, wait 4.7, barrier 4.4
```

v2 一列来自另一个进程（`profile_version.py`，输入 seed 不同），同进程里那次 CUTLASS 为 925 us /
tensor 44.8%，可以和上面直接对照。

按 8.2 的顺序读这张表：

1. **LaunchStats 先对齐。** grid 都是 320，smem 都把驻留卡在每 SM 1 个 CTA，v4 的 block 是
   256 线程（8 warp），这正是 v5 的改动；寄存器 230 对 126、指令数 40.6M 对 35.9M，与第 4 节
   v5 的历史记录完全一致，说明历史数字在当前代码上可以复现。
2. **SOL 两边几乎相同。** SM 吞吐就是 tensor 管线利用率，约 46%；L2 31%，DRAM 只有 10–14%。
   这不是带宽瓶颈。46% 离 100% 还远，但不能直接推出「还有一倍可挖」：峰值按哪种 MMA 计算
   （GeForce 卡 FP8 配 FP32 累加的吞吐是否低于 FP16 累加）本次没有核实，需要先查清再定目标。
3. **调度器看「卡在同一处」。** 两边最大的 stall 都是 math pipe throttle，即等 Tensor Core 管线；
   CuTe 的数值约是 CUTLASS 的 2.4 倍，但这是「每次发射时平均有几个 warp 处于该状态」，
   v4 每调度器的活跃 warp 本来就多一倍（2.05 对 0.97），等待中的 warp 自然更多。耗时相同，
   eligible warp 也差不多，就不能把这个比值当成「CuTe 更慢」的证据，这是 8.2 末尾那条警告的实例。
4. **barrier 4.4 是 v4 独有的新线索。** 8 warp 共用一个 CTA，同步点等待变多；它目前没有拖慢
   总耗时，但如果以后想再压，下一步该换 `SourceCounters` 看 barrier 集中在主循环还是尾处理。
5. **DRAM 不是信号，是反例。** 只看第一次采样，CuTe 14.3% 对 CUTLASS 10.4%，很容易得出
   「CuTe L2 复用更差」；但同一个 CUTLASS kernel 在同一进程里三次就在 10% 到 17% 之间跳。
   冷缓存下这个 kernel 的 DRAM 占用很低，小的绝对波动换算成百分比就很大。单次差异落在
   自身波动区间里，不能拿来立假设；真要查 L2 复用，先多采几次、比命中率与字节数，而不是利用率。
6. **v2 对照。** 重建版 v2 在这个点慢 11%（1030 对 925 us），tensor 管线利用率也低（41% 对 45%），
   与第 4 节「128x128 档大 M 慢 11–15%」同方向；它只是一个点，不代表 v2 的全形状结果。

一个容易踩的坑：ncu 会按报告自动选时间单位，v4 报告里 Duration 是 us（925.28），v2 报告里同一个
CUTLASS kernel 显示成 ms（0.9246）。用 `--page raw --csv` 导出时第二行是单位行，脚本里要读它，
不要直接拿数字比较。

### 8.5 每次优化该留下什么

至少保留：代码修订与脏改动、GPU / 驱动 / CUDA / DSL / ncu 版本、完整命令、输入 seed、
M/N/K、dtype、tile、整除路径、warp / stages、原始 `.ncu-rep` 或 CSV，以及每个点的耗时样本。
在记录里依次写：

```text
现象：哪个形状慢，测量条件是什么？
证据：哪个 report / kernel / 指标，单位和分母是什么？
假设：这些证据为什么指向这段代码？还有什么替代解释？
改动：这次只改变了哪个因素？
结果：耗时是否下降，预期指标是否随之变化，其他形状有没有退化？
边界：哪些硬件、形状、执行路径还没有验证？
```

正确性、性能和解释是三项不同的验证。指标变好但总耗时没改善，不能当成有效加速；
耗时变好但指标未支持原假设，也应该保留结果、修正解释，而不是倒推一个故事。
对一年左右经验的学习目标，能把这条证据链讲清楚，比熟记 SASS 指令编码更重要。

官方参考（CLI 参数及指标定义；不同版本可能有差异）：

- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Source 页与指令计数定义](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html)

## 9. sm_120（RTX 5090）分档

2026-11-06 在 AutoDL 的 RTX 5090（170 SM，L2 96 MiB，驱动 595.71，nvidia-cutlass-dsl 4.6.1）上对 Qwen3.5-9B
的 7 个 FP8 投影 (N, K) 重新定分档，结果写进 `kernel.py` 的 `_RTX5090_PLAN`。CUTLASS 2.x 已删除，
对照对象是改动前的本实现默认路径（v4 + 从 CUTLASS 移植的 5090 分档），cuBLASLt 只作参考。

### 9.1 测量口径

分档表 `_RTX5090_PLAN` 的生成规则：密集 M 扫描（M<=128 步长 8、<=512 步长 16、<=2048 步长 32，每点 21 个
(tile, splits) 候选交替 9 轮）取比值最小的候选；相差不足 2% 时优先沿用上一测点的配置，再取少切 K 者。
表的断点就是测点：BM 为 32 倍数的 tile 在两个相邻测点之间 M 方向 tile 数不变，测点之间的 M 用上方测点
实测过的配置。

容器没有性能计数器权限，不能用 ncu，改用 CUPTI 的 kernel 活动记录（`torch.profiler` 的 CUDA 活动，
不读计数器）：

- 每个点的候选在同一进程里逐轮交替，每次 kernel 前对 256 MiB 缓冲做一次写入刷 L2；
- 按刷 L2 的 kernel 切段，段内 kernel 时长求和（split-K 是单 kernel，段内只有一个）；
- 比值取逐轮配对比值的中位数，抵消调频漂移；不锁频，所以只看比值；
- 同一进程开过大量 profiler 会话后 CUPTI 会成批丢记录：每轮单独开会话，丢记录整轮重测，连续失败就
  退出由外层脚本重启续跑。

### 9.2 结论

- **新增 BM=64/96 档。** 中等 M 原先只能在 32 行与 128 行 tile 之间选：前者让每个 CTA 都重读整列 B，
  后者在 M 方向填充浪费大。新增 `m64n64`、`m64n128`、`m64n256`、`m96n128` 后，例如 N=12288、M=192
  从 82.0 us 降到 55.4 us（cuBLASLt 56.6 us），N=8192、M=320 从 89.5 us 降到 56.0 us。
- **split-K 用于窄 N 与长 K。** N=64、M<=16 的段数取 8，耗时降到 0.48–0.51；N=1024 小 M 降到 0.62–0.67；
  N=4096、K=12288 小 M 切 2 段降到约 0.92。宽 N 的 decode 已有足够 CTA，切 K 没有收益。
- **大 N 的 decode 已贴着显存读带宽。** 同口径下 FP32 `sum` 的只读带宽：16 MiB 1077 GB/s、32 MiB
  1346 GB/s、50 MiB 1422 GB/s、100 MiB 1508 GB/s。M=1 时 GEMM 用时：16 MiB 权重 14.1 us（sum 15.6 us），
  32 MiB 24.8 us（24.9 us），50 MiB 36.0–36.5 us（36.9 us），100 MiB 70.3 us（69.5 us）。所以专门再写
  decode kernel 的空间不大。
- **分档表的断点就是测点。** 第一版按稀疏 M（20 档）取最优、测点之间沿用上方配置，在中间 M 上出现
  1.40 倍退化（N=1024、M=1280）。改为密集扫描：M<=128 步长 8、<=512 步长 16、<=2048 步长 32，
  每点 21 个候选、9 轮；BM 是 32 倍数的 tile 在相邻测点之间 M 方向 tile 数不变。

门禁（35 档 M × 7 形状，15 轮；其中 M=1、24、56 与密集扫描的测点重合，其余 224 点是扫描没测过的 M）：

```text
全部     points=245  geomean(new / old)=0.844  worst=1.026  best=0.477  >1.03: 0
未扫描   points=224  geomean(new / old)=0.845  worst=1.014  best=0.478  >1.03: 0
```

### 9.3 端到端

9B W8A8 FP8 + FP8 KV + CUDA graph（README Table A TPOT 的 `w8a8_fp8kv` 臂，max_num_seqs=64），
旧分档与新分档各起 3 个进程交替运行，取中位数；TPOT 是 prompt 1024、输出 256 的稳态逐 token 间隔：

| 指标 | 旧分档 | 新分档 | 新/旧 |
| --- | --- | --- | --- |
| TTFT，prompt 1024 | 50.47 ms | 48.50 ms | 0.961 |
| TTFT，prompt 2048 | 94.56 ms | 90.47 ms | 0.957 |
| TPOT，并发 1 | 7.844 ms | 7.584 ms | 0.967 |
| TPOT，并发 8 | 8.136 ms | 7.889 ms | 0.970 |
| TPOT，并发 32 | 9.302 ms | 9.099 ms | 0.978 |
| TPOT，并发 64 | 11.190 ms | 11.055 ms | 0.988 |

三轮之间同一臂的最大/最小差在 0.5% 以内，只有新分档并发 32 例外（9.089–9.239 ms，约 1.65%）。FP8 冒烟的 3 条 greedy 输出与旧分档
逐字相同；split-K 只改变 FP32 求和顺序，不保证所有输入逐位一致。

### 9.4 复现

脚本与结果在本地 `data/cute-fp8-gemm-sm120/`（不入库）：

```bash
bash data/cute-fp8-gemm-sm120/run_sweep.sh   # 稀疏 M 全候选扫描（sweep.py）
bash data/cute-fp8-gemm-sm120/run_mid.sh     # 中等 M 加 BM=64/96 候选
bash data/cute-fp8-gemm-sm120/run_dense.sh   # 密集 M 扫描
python3 data/cute-fp8-gemm-sm120/derive_dense.py data/cute-fp8-gemm-sm120/sweep-dense.json 0.02   # 生成分档表
bash data/cute-fp8-gemm-sm120/run_gate.sh data/cute-fp8-gemm-sm120/gate-dense.json <M 列表>       # 新旧门禁
bash data/cute-fp8-gemm-sm120/run_e2e.sh     # 9B 端到端 A/B（需要旧分档的对照树）
```

换卡、换模型形状或改 kernel 主体后，分档表要按同一流程重测。

## 10. sm_120 专用实现：TMA + warp specialization（`sm120.py`）

2026-11-07 在同一台 RTX 5090 上写了 sm_120 专用实现；起初与 v5 按档混用，收尾时 sm_120 改为全部走它（10.4）。口径同 9.1（CUPTI kernel 时长、刷 L2、
逐轮配对比值）；容器没有性能计数器权限，下文的原因分析来自计时对照与交叉编译出的 SASS，未用 ncu 证实。

### 10.1 结构

```text
warp 0..W-1   MMA warp：ldmatrix + mma.sync（与 v5 同一 TileConfig、同一 MMA 排布与 ldmatrix 视图）
warp W        生产 warp：每个 k-tile 等 empty mbarrier，登记期望字节，发 A、B 两条 TMA
边界          TMA 对越界行 / 列 / K 尾部填零，TMA store 裁掉越界输出；没有 K 余数左移与整除特化
尾处理        寄存器内融合 scale（顺序同 v5）-> stmatrix 写 128 B swizzle 的 sC -> warp 0 发 TMA store
split-K       workspace 格式、计数器与固定 z 序归约与 v5 相同
```

sm_120 没有 wgmma / tcgen05，MMA warp 仍要自己 ldmatrix 再 mma.sync；TMA 能省的只是 v5 的 cp.async
发射与地址计算，而这部分在 sm_89 上已压得很小。所以收益上限本来就是个位数百分比，主要在中等 M。

### 10.2 优化过程

| 步骤 | 代表点 / 门禁几何平均（sm120 / v5，同 tile 同 splits） | 判断 |
| --- | --- | --- |
| 首版（动态 stage 号，ldmatrix 包在「下一 k-tile 存在」分支里） | 112 点 1.049，最差 1.177 | 起点 |
| 主循环按 stages 静态展开 | 112 点 1.049 | 无变化，瓶颈不在地址计算 |
| 去掉生产 warp（warp 0 在 k-tile 末尾的 CTA 屏障后补发 TMA） | 112 点 1.094 | 更差，弃用 |
| ldmatrix 无条件发出 + 主循环拆成「完整轮次 + 尾部」 | 112 点 1.018 | SASS 里 mma 之间约 470 条 MOV 来自分支汇合的 phi，拆掉后大幅减少 |
| 尾处理改为每线程 16 B 直写（不走 TMA store） | 11 个代表点 1.023（TMA store 1.017） | 无收益，保留 TMA store |
| stage 号回到动态 | 代表点 1.049 | 更差 |
| 加深流水（m16 8 级、m32 7/8 级、m64n64 6 级）或让 stages 整除 k-tile 数 | m32 在 M=64 慢到 1.26–1.32 | 更差 |
| TMA L2 hint（B evict_first，A evict_last） | 代表点 1.023 | 噪声内 |
| MMA warp 加倍（m16 1x4，m32/m64n64/m64n128/m96n128 2x4，wide 4x2） | 代表点 1.003，112 点 0.997 | 采用为 sm120 专用档（`*w4` / `*w8`） |

最后一步的解释：TMA 版的 MMA warp 只剩 ldmatrix 和 mma，4 个 warp 不足以掩盖二者之间的依赖延迟；v5 的
同一档里搬运指令本身就提供了可交错的工作。

### 10.3 剩下的差距

- **小 kernel 的固定开销。** N=64 / 1024 的 decode GEMM 只有 5–7 us，sm120 每次多约 0.5 us：mbarrier 初始化
  加一次 CTA 同步，以及首条 TMA 要先取描述符（kernel 参数，launch 后第一次访问）。
- **带宽受限的 decode。** N=12288、M<=64 的 m64n128 与 N=4096、M<=64 的 m32 用任何 warp 排布都比 v5 慢
  2–8%；大 M 已在 FP8 算力上限附近（M=2048、N=24576 约 434 TFLOPS），sm120 只快约 1%。
- **cluster multicast 不可用。** CUTLASS 4.6.1 的 sm_120 示例把 cluster 固定为 1x1x1，没有 Hopper 上靠
  multicast 省 L2 读的手段。

### 10.4 分档表

**第一版（v5 / sm120 混选，已替换）。** 每档带实现版本，M<=128 按逐测点扫描、sm120 至少快 1% 才换，
M>128 按 tile 选实现，门禁测到 sm120 慢 3% 以上的区间退回 v5。对旧表（全 v5）取扫描没测过的
32 档 M × 7 形状、11 轮：224 点 geomean 0.984，M<=128 为 0.987，128<M<=512 为 0.974，M>512 为 0.985。

**测量偏差。** 一轮里放很多候选时，同一配置因所处位置与前后邻居不同，中位耗时可差 5–17%；门禁脚本
又固定 v5 在前、sm120 在后。改为每个候选单独与基线两两比较、奇偶轮交换先后，并加一个与基线相同的
对照（它的比值就是噪声，落在 ±2% 内）后，decode 区 sm120 的劣势大多消失。

**新 decode 档。** TMA 没有 cp.async 的「每线程搬运量整除 tile」约束，可以用 v5 不能用的排布：BM=16 配
8 个 MMA warp（`m16n128w8`）、宽 BN 配少 warp（`m32n128`、`m16n256`）、BK=64 换更宽的 BN
（`m64n128k64w8`、`m64n256w8`）。大 B tile + 少 warp 时 v5 会卡在 cp.async 发射上，TMA 不会。

**split-K 偶发错值。** sm120 开 split-K 时，只要 tile 的 smem 小到一个 SM 能同时驻留 2 个 CTA
（约 50 KB 以下），输出会偶发出现零散错值；同 tile 的 v5、或只能驻留 1 个 CTA 的 sm120 配置都不出错。
根因：每个 stage 最后一个 k-block 的 ldmatrix 在上一轮发出，要到下一条 mma 读寄存器时才等它的 scoreboard，
而 mbarrier arrive 不等 ldmatrix 读完 smem；原来在最后一个 k-block 开头就把 stage 交还生产 warp，下一条 TMA
可能覆盖还没读完的数据。双 CTA 驻留时 MMA warp 被另一个 CTA 抢走发射槽，这个窗口才会被撞上。修复是把
交还挪到这条 mma 之后。

**当前表（全 sm120）。** `_RTX5090_PLAN` 的每档是 `(max_m, tile, splits)`，sm_120 默认入口只走 sm120：

- M<=128：sm120 候选（专用档 × splits）对旧纯 v5 表逐测点两两比较（M=1、2、4、8，之后步长 8），
  每测点取 sm120 最优，[最优, 最优 × 1.01] 内优先沿用上一测点、再少切 K；
- M>128：沿用第一版的断点与 (tile, splits)，原 v5 档换成同 CTA tile 的 MMA warp 加倍变体
  （m32→m32w8、m64n64→m64n64w8 等）；
- 表外形状与 M>2048 走旧分档的 tile，同样用 sm120 执行。

扫描测点上（每档取 sm120 最优对旧 v5），各形状 geomean 0.95–0.98；仍慢于 v5 的点有意接受：

```text
N=1024        M=1 1.04、M=24 / 48 约 1.02、M=120 / 128 约 1.07（kernel 约 7 us，固定开销占比大）
N=4096        M=112–128 1.02
N=4096,K=12288 M=64 1.02
N=12288       M=40–64 1.01–1.02
其余          个别点 <= 1.012
```

**补扫修表。** 第一次整体对比（下表「首版」）在三处退化：N=1024 decode、N=12288 的 M=20–60、
N=64 的 M=512–1024。补扫 N=1024 的 M∈{3..60} 共 12 点、N=12288 的 M∈{20..60} 共 7 点、N=64 的
M∈(432, 2016] 共 12 点，与 dense 测点合并后按同一规则重选（`derive_sm120.py`）。N=64 大 M 改回 m32 / m32w8
并换段数，N=12288 的 M=17–32 改为 m32n256 / m32n128w8。

**整体对比**：当前默认入口对旧纯 v5 表，取扫描没测过的 19 档 M（3 到 2000）× 7 形状，两两交替 9 轮。
这两列测的是 stage 交还修复之前的 sm120 kernel；修复只把一次 mbarrier arrive 挪后一条 mma，
修复后只重测了 N=12288 的 M=36–128（见下），整表没有重测：

```text
                首版（全 sm120，未补扫）    当前（补扫后）
全部 133 点     0.982，worst 1.131，>1.03: 15    0.979，worst 1.096，>1.03: 12
M<=128          0.979                            0.976
128<M<=512      0.979                            0.977
M>512           0.992                            0.991
按形状（当前）  N=4096 0.939，N=4096/K=12288 0.961，N=8192 0.981，N=64 0.983，N=24576 0.984，
                N=12288 0.991，N=1024 1.016
```

剩下的退化：

- N=1024 decode（M<=44 有 5 点慢 5–10%）。kernel 只有约 7 us，同配置对照的偏差最大到 7.6%，同一 M
  在补扫里最优 sm120 档比 v5 快 3–4%、在整体对比里又慢 5%，逐点重选已在噪声里；底子是 sm120 每次 launch
  多出的固定开销。
- N=12288 的 M=36–60：修复前慢 4–5%；修复后重测，表内的 m64n128k64w8（不切 K）在 M=36 / 44 / 52 / 60 / 64
  上对 v5 为 0.980 / 1.005 / 0.990 / 0.973 / 0.982（M=64 最优是 m32n256），M=112–128 的 m64n64w8 为 0.99–1.01，
  这一段已追平或略快于 v5。
- 其余单点（N=64 M=768 / 1536、N=1024 M=124）为 1.03，在噪声边缘。

**补扫中的错值来自修复前的代码。** 补扫时 m64n128k64w8 配 splits=2（N=12288、M=112）出现过错值，核对后是
远端同步的是修复前的 sm120.py；修复版在同一 tile、splits=2、M=72 / 100 / 112 / 120 / 128 上各跑 200 次全部正确。

### 10.5 端到端

9B W8A8 FP8 + FP8 KV + CUDA graph，引擎参数与 9.3 相同；旧表（全 v5）与新表两臂交替各 2 个进程，取均值：

| 指标 | 旧表（v5） | 新表（v5 / sm120） | 新/旧 |
| --- | --- | --- | --- |
| TTFT，prompt 1024 | 48.51 ms | 48.18 ms | 0.993 |
| TTFT，prompt 2048 | 90.42 ms | 89.63 ms | 0.991 |
| TPOT，并发 1 | 7.593 ms | 7.610 ms | 1.002 |
| TPOT，并发 8 | 7.911 ms | 7.868 ms | 0.995 |
| TPOT，并发 32 | 9.107 ms | 9.110 ms | 1.000 |
| TPOT，并发 64 | 11.081 ms | 11.104 ms | 1.002 |

TTFT 快约 1%（prefill 的中等 / 大 M GEMM 走 sm120）；TPOT 在两轮之间的波动（新表并发 1：7.563–7.657 ms）
范围内，decode 端没有可测出的变化。

### 10.6 复现

脚本与结果在本地 `data/cute-fp8-gemm-sm120-tma/`（不入库）；远端所有 GPU 命令都套
`flock /root/autodl-tmp/gpu.lock`，与同卡上其它 workspace 互斥：

```bash
bash data/cute-fp8-gemm-sm120-tma/run_gate.sh <out.json> <M 列表>        # 同 tile 同 splits：sm120 对 v5
bash data/cute-fp8-gemm-sm120-tma/run_sweep.sh <out.json> "" <M 列表>    # decode 区两种实现候选扫描
python3 data/cute-fp8-gemm-sm120-tma/derive.py old_plan.json sweep-decode.json 0.01   # 第一版混选表
bash data/cute-fp8-gemm-sm120-tma/run_gate_new.sh <out.json>               # 第一版对旧表（测点之间的 M）
bash data/cute-fp8-gemm-sm120-tma/run_dense.sh                             # decode 区 sm120 候选两两比较
bash data/cute-fp8-gemm-sm120-tma/run_fill.sh                              # 三段退化区间补扫
python3 data/cute-fp8-gemm-sm120-tma/derive_sm120.py 0.01 <仓库根>        # dense + fill 合并生成表
python data/cute-fp8-gemm-sm120-tma/stress_split.py                        # 表内 split 档重复正确性
bash data/cute-fp8-gemm-sm120-tma/run_final.sh                             # 当前默认入口对旧纯 v5 表
bash data/cute-fp8-gemm-sm120-tma/run_e2e.sh                               # 9B 端到端 A/B
```
