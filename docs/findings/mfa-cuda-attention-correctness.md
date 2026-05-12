# 迁入的 mini-flash-attention CUDA 核：三个正确性缺陷

## 结论

2026-08-12 把 `mini-flash-attention` 的 CuTe FlashAttention 核迁入
`operators/attention/cuda/` 时，用独立 PyTorch oracle 对拍发现**三个**在上游源码里就
存在的正确性缺陷。三个都不会让输出变成 NaN 或 Inf，只检查 `finite` 的测试全部漏掉；
其中两个在 nano-vLLM 的真实执行路径上必然触发。

上游的测试矩阵只覆盖"等长 varlen + 顺序块表 + 单一 num_splits"，这正是三个缺陷都能
存活的组合。它们不是迁移过程引入的，也不构成对上游实现的否定——缺陷来自其覆盖范围
与本项目需求的差集。

| # | 缺陷 | 触发条件 | 症状 |
| --- | --- | --- | --- |
| 1 | paged tile 跨物理块 | `page_block_size < 64` 且块表乱序 | 读到相邻物理块的 KV，相对误差 0.18–0.51 |
| 2 | causal 掩码左上对齐 | `seqlen_q != seqlen_k`（cached prefix） | 掩掉本应可见的全部前缀，相对误差 ~1.2 |
| 3 | shared memory 复用竞争 | 与 warp 调度相关，随 `num_splits` 显形 | 归一化用到被覆盖的归约结果，相对误差 ~0.1 |

## 缺陷 1：paged tile 跨物理块

`prefill.cuh` / `decode.cuh` 的 `get_{k,v}_gmem_ptr` 每个 `kBlockN` tile 只解一次
block table，然后按固定 row stride 连续读 `kBlockN` 行。上游把 `kBlockN` 固定成 64，
隐含假设"一个 tile 落在一个物理页内"。

nano-vLLM 的 `kvcache_block_size` 默认是 **16**，一个 64 行的 tile 会横跨 4 个物理块。
物理块乱序时读到的就是别的序列的 KV。

**处理**：按 page size 特化 tile 宽度（16/32/64 三档），并在 wrapper 处校验
`page_block_size` 是 >=16 的 2 的幂。映射只在 `dispatch.h` 的 `paged_block_n()` 里
定义一次，device 侧的 `PAGED_BLOCK_N_SWITCH` 与 host 侧的 split 启发式都取它的返回值——
最初的实现在两处各写了一遍，负向对照时才发现只改其中一处不会生效。

**负向对照**（把 `paged_block_n()` 强制返回 64 并关掉守卫后重跑
`operators/attention/test.py --backends cuda`）：

```
failed  : 16
  flash_attn_varlen_func_cuda paged fp16 page=16 乱序块表   err=4.869e-01  tol=3.0e-03
  flash_attn_with_kvcache_cuda fp16 page=16 splits=1        err=2.704e-01  tol=3.0e-03
  flash_attn_varlen_func_cuda paged bf16 page=16 乱序块表   err=5.113e-01  tol=3.0e-02
  ...（page=16 与 page=32 全部失败，page=64 / 256 全部通过）
```

全部 16 个失败用例的输出都是 finite 的。这条对照同时证明了两件事：特化确实是必需的，
以及顺序块表 + 只查 finite 的测试无法充当验收。

## 缺陷 2：causal 掩码按左上对齐

`prefill.cuh` 的 `set_mask` 判据是 `col > row`，即 query 局部行号直接当绝对位置用。
只有 `seqlen_q == seqlen_k` 时这才成立。

prefix-hit 与 chunked prefill 送进来的 Q 只有新 token，K/V 却是 cached+new 的全量，
query 局部行 `i` 的真实位置是 `causal_offset + i`（`causal_offset = seqlen_k - seqlen_q`）。
少了这个偏移，cached 前缀会被整段掩掉。`n_block_max` 的对角线早退也要跟着右移，
否则前缀所在的 tile 根本不会被遍历。

flash-attn、本仓库的 Triton kernel 和 PyTorch oracle 用的都是右下对齐语义，
所以这是 CUDA backend 单方面的偏差。

**处理**：`set_mask` 增加 `causal_offset` 参数，`n_block_max` 改为
`min(n_blocks, ceil_div(causal_offset + (m_block_idx + 1) * kBlockM, kBlockN))`。

## 缺陷 3：shared memory 复用竞争

`decode.cuh` 在主循环结束后把 `smem_data` 开头当作 `warp_max_val` /
`warp_expsum_val` 的暂存区，每个线程遍历读取全部 warp 的结果算 global max 与 expsum。
紧接着 `warp_output` 复用**同一块** shared memory，而两者之间没有 `__syncthreads()`。

先算完的 warp 会在慢 warp 还在读归约结果时就覆盖它们，慢 warp 于是拿到偏小的
global max/expsum 并做出错误的归一化。

这个竞争与 split 无关，但是否显形取决于 warp 调度，所以表现为"某些 `num_splits` 下
偏差 1e-1、换个配置又正常"：

```
page=128 lengths=[259, 1, 128]           # 修复前，逐序列 max_abs_err
   cuda s=1: [0.0,     0.0, 0.0    ]
   cuda s=2: [3e-05,   0.0, 0.07739]
   cuda s=4: [0.00012, 0.0, 0.06458]
   cuda s=8: [0.03398, 0.0, 0.0    ]
```

只跑单一 `num_splits` 配置的测试有很大概率完全看不到它。

**处理**：在归约读取与 `warp_output` 写入之间加一道 `__syncthreads()`。修复后同一组
输入在 `splits ∈ {1,2,4,8}` 下的误差全部回到 ~1e-4。

## 方法说明

判据是 `operators/attention/pytorch/baseline.py` 的 FP32 独立实现，paged 场景先按块表
**显式 gather** 成连续 K/V 再算 attention，不复用任何 backend 的地址计算。缺陷 1 正是
只有在 oracle 与 kernel 的寻址相互独立时才暴露得出来——若 oracle 复用同一套 tile 地址
helper，两边会一起错。

复现：

```bash
CUTLASS_DIR=/path/to/cutlass uv run python operators/attention/test.py
```

## 环境

- GPU：NVIDIA GeForce RTX 4070 SUPER，12282 MiB，SM 8.9
- Driver：610.57.04
- PyTorch / CUDA / Triton：2.10.0+cu128 / 12.8 / 3.6.0
- 上游源：`mini-flash-attention` @ `5dbe4ae`（工作树有未提交改动，只读提取）
- CUTLASS：`9d79de0`，BSD-3-Clause

## 未覆盖

- 只验证了 head_dim 64/128；本 backend 显式拒绝其他档位，未测。
- 未验证 sliding window 语义：wrapper 不暴露该参数，上游代码路径未纳入对拍。
- 三个修复都只以 correctness 为目标，未测量它们对 kernel 延迟的影响。
