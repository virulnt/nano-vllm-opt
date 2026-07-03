# block_size=16 paged prefill tile 网格搜索

> **归档说明：** 本报告保留历史数字与方法边界；对应的评测、导出和测试入口已移除，以下不再保留可执行复现命令。


> 对应 `.superpowers/specs/2026-07-28-kvcache-block-size-16-design.md` §4.2。
> 环境：RTX 4070 SUPER 12GB，CUDA 12.8，torch 2.10.0+cu128，triton 3.6.0，
> commit `8c515c1`（main）。全程 eager，`TORCH_COMPILE_DISABLE=1`（`tests/conftest.py`
> 默认值，本次是独立脚本，未经过 conftest，手工确认未启用 `torch.compile`）。
> 原复现入口已移除。

> **符号改名说明（T1，2026-08-19）**：本报告正文引用的 `paged_prefill_int8_triton`
> 已重命名为 `paged_prefill_quantized_triton`（`.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md`
> §3.2，因为该 kernel 早已同时服务 INT8 与 FP8 两档 payload，旧名字只反映了历史上先实现的那一档）。
> 纯符号重命名，tile 参数（`BM/num_warps/num_stages`）与实现未变，下方数字继续有效，
> 不需要重跑。

## 一、目的与方法

`kvcache_block_size` 从 256 改为 16 后，`triton_prefill.py` 的 paged prefill kernel
里 `BN`（K/V tile 宽度）必须整除 `block_size`；原来的 `BLOCK_N=64` 网格搜索是在
`BN=64` 下选出的，`BN=16` 时 tile 内循环步数、寄存器占用特征都变了，不能直接复用。
本次固定 `BN=16`，对 `BM ∈ {32,64,128} × num_warps ∈ {2,4,8} × num_stages ∈ {2,3,4}`
做穷举（跳过 `BM < num_warps*16` 的非法组合），FP16 与 INT8 paged prefill 各扫一遍。

形状：Qwen3-4B `num_q_heads=32 / num_kv_heads=8 / head_dim=128`
（来自 `~/huggingface/Qwen3-4B/config.json`），4 个 `(num_seqs, ctx_len, query_len)`：
`(1,512,512) (1,4096,512) (4,2048,256) (8,1024,128)`，每形状 10 次 warmup + 30 次计时，
`torch.cuda.synchronize()` 前后打点。

**已知局限**：本次搜索样本量（4 形状 × 30 次）小于原 256/BN=64 搜索使用的 8 形状；
只覆盖 chunked-prefill/prefix-hit 场景，未单独测极短（query_len<32）与极长
（ctx_len>16K）尾部形状。作为首次让 block_size=16 跑通的最小充分搜索，
不是与原搜索同等覆盖度的最终调优。

## 二、结果

### FP16 paged prefill（`paged_prefill_triton`）

Top 5（按 4 形状延迟总和排序，ms）：

| BM | warps | stages | (1,512,512) | (1,4096,512) | (4,2048,256) | (8,1024,128) | 总和 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 128 | 4 | 4 | 0.072 | 0.770 | 0.626 | 0.356 | 1.823 |
| 128 | 4 | 2 | 0.069 | 0.755 | 0.673 | 0.356 | 1.853 |
| 128 | 4 | 3 | 0.066 | 0.783 | 0.646 | 0.368 | 1.863 |
| 128 | 8 | 3 | 0.066 | 0.786 | 0.656 | 0.388 | 1.897 |
| 128 | 8 | 4 | 0.067 | 0.839 | 0.722 | 0.358 | 1.985 |

选定：**BM=128, num_warps=4, num_stages=4**。`BM=128, w=4` 系三档（s=2/3/4）互相在
噪声范围内（<3%），`w=2` 在同样 `BM=128` 下慢 3× 以上（tile 内 K/V 循环步数因
`BN=16` 变多，warps 太少无法把访存延迟藏住），`w=8` 又因 occupancy 下降变慢。

### INT8 paged prefill（`paged_prefill_int8_triton`）

Top 5：

| BM | warps | stages | (1,512,512) | (1,4096,512) | (4,2048,256) | (8,1024,128) | 总和 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 128 | 4 | 2 | 0.079 | 1.029 | 0.810 | 0.425 | 2.343 |
| 64 | 2 | 4 | 0.100 | 1.270 | 0.966 | 0.529 | 2.864 |
| 32 | 2 | 4 | 0.091 | 1.225 | 1.058 | 0.530 | 2.904 |
| 64 | 2 | 2 | 0.100 | 1.291 | 1.000 | 0.529 | 2.920 |
| 64 | 2 | 3 | 0.117 | 1.327 | 1.070 | 0.572 | 3.086 |

选定：**BM=128, num_warps=4, num_stages=2**，领先第二名 22%，不是噪声级差距。
与 `BN=64` 时代的 `INT8_BLOCK_M=64` 结论不同——`BN=16` 下 `BM=128` 反而最优，
`BM=128, w=2, s∈{2,3}` 明显劣化（0.539~0.644ms 起步，`s=3` 甚至到 13.4ms 总和，
怀疑是 pipeline 深度与小 tile 形状冲突导致的调度病态，未继续深挖，因为已有明显更优解）。

## 三、结论与未覆盖

- 已选定值写入 `myvllm/kernels/triton_prefill.py` 的
  `BLOCK_M_SMALL/NUM_WARPS_SMALL/NUM_STAGES_SMALL`（FP16）与
  `INT8_BLOCK_M_SMALL/INT8_NUM_WARPS_SMALL/INT8_NUM_STAGES_SMALL`（INT8）。
- **寄存器压力/spill 已核验**：`tests/kernels/test_paged_prefill_int8.py::
  test_paged_prefill_int8_block_size_16_register_pressure`（新增）实测选定配置
  （`BM=128,w=4,s=2`）在 head_dim=64 时 `n_spills=0/n_regs=215`，head_dim=128 时
  `n_spills=8/n_regs=255`——与 256 时代的 `BM=64,w=4` 配置（head_dim=128 时
  `n_spills=8`）同量级，未出现配置塌陷迹象。
- 未与 `varlen_prefill_triton`（非分页、fresh prefill）路径重复对比——该路径不读
  KV cache block，不受 `block_size` 变化影响，配置未改动。
- 相对 256/BN=64 时代的绝对延迟没有做同形状对照（形状定义不同：旧搜索用
  `(ctx, query_len)`，本次用 `(num_seqs, ctx_len, query_len)`），因此本文档只能证明
  "16 场景下这套配置在扫过的候选里最优"，不能回答"16 比 256 快还是慢"——
  这个问题留给 §4.2 提到的 `results/kv-cache/eviction/report.md` 端到端数据。
