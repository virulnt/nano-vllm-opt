# 决策：是否下沉原生 CUDA 量化分页 prefill（T17）

> **归档说明：** 本页保留历史决策依据；相关性能评测入口已移除。

> 对应 `.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md` §3.8/T17。
> 这是一页结论，不是 kernel 交付物；证据来自
> [`decode-native-cuda.md`](decode-native-cuda.md) 的实测 decode 延迟对照与
> [`tile-search.md`](tile-search.md) 的既有 Triton prefill tile 选型。

## 范围更新（2026-08-19）

这份原有决策的证据只是否定**性能导向的 CuTe/MMA prefill 投入**。随后用户明确要求补齐
INT8/FP8 correctness-first CUDA paged prefill；现行实现直接读取 payload、FP32 scale 页和
block table，不物化 dense KV，也不以 Triton 作 fallback。因而本页不再是当前能力矩阵的
否决依据：`attention_backend="cuda"` 已支持 prefix/chunked prefill。它仍不能构成任何
性能、质量或端到端收益结论；这些都尚未重测。

## 历史结论：当时不下沉性能实现

本次实测时，没有为量化（INT8）分页 prefill 开发原生 CUDA 消费端实现。彼时分页 prefill
（prefix/chunked 命中）固定走 Triton `paged_prefill_quantized_triton`，
`attention_backend="cuda"` 对该路径显式 `NotImplementedError`。

## 依据

1. **decode 选择 SIMT 而非 Tensor Core 的理由在 prefill 上不成立，反而反过来
   支持 Tensor Core**。T9 选 SIMT warp-per-token 映射，唯一理由是 decode 的
   `M=1`（单 query 行）让 MMA tile 利用率上限约 6%（迁移 spec §3.6.1）。
   分页 prefill 恰恰相反：`BM≫1`（一个 tile 处理上百个 query 行），QK 与 PV
   都是货真价实的矩阵乘，是 Tensor Core 的目标 workload，不是 SIMT 的目标
   workload。把 decode 那套 SIMT 设计原样搬到 prefill 上没有意义；真要做，
   需要的是另一套基于 CuTe/MMA 的实现——工作量与 decode 完全不是同一量级。
2. **decode 的实测结果本身是喜忧参半的，不构成"原生 CUDA 明显更优"的信号**
   （见 [decode-native-cuda.md](decode-native-cuda.md) 结论一~三）：batch=1
   时原生 CUDA 全线慢于 Triton 1.6~2.3×；batch≥8 才反超 28~34%，且这个反超
   现象没有做 profile 归因，不知道是否能复制到 prefill 这种完全不同的访存
   与计算特征上。用一个"部分场景更快、部分场景更慢，且不知道为什么"的
   decode 结果去论证"值得为 prefill 投入一套新 kernel"，证据强度不够。
3. **Triton 分页 prefill 已经有过专门的 tile 网格搜索**
   （[tile-search.md](tile-search.md)：`BM/BN/num_warps/num_stages` 穷举，
   INT8 档选定 `BM=128, num_warps=4, num_stages=2`），这条路径不是"没人调过
   的默认实现"，而是已经有针对性优化投入的现状基线。要证明原生 CUDA 值得
   投入，需要证明能打赢这个已调优的基线，而不是打赢一个未调优的假想对手。
4. **分页 prefill 不是 decode 的性能瓶颈路径**：本项目的核心不变式明确"新鲜
   prefill 有意走原精度 KV"，分页 prefill 只覆盖 prefix hit 与 chunked
   prefill 场景，不是每个请求都会走到；而 decode 是每个 token 都要执行的
   路径，序列生成越长 decode 占比越高。把有限的工程投入放在 decode（已完成，
   T9-T11）而不是相对低频的分页 prefill 上，符合"先做收益最大的事"的判断。

## 三条反面证据（如果出现，应重新评估本决策）

- decode 的 batch≥8 反超现象若经 profile 归因后确认是"SIMT 在这个 GQA
  形状下确实存在架构性优势、且该优势可预期地迁移到矩阵化 workload"，则值得
  重新评估。
- 若未来 Triton 分页 prefill 遇到明确的、tile 调优解决不了的瓶颈（如
  寄存器溢出导致的塌陷配置反复出现，见 tile-search.md 的塌陷案例），且原生
  CUDA CuTe 路径证明能绕开，则值得重新评估。
- 若分页 prefill 的调用频率因为产品需求变化（比如大幅提高前缀复用率）而
  显著上升，收益模型会变化，值得重新评估。

## 非结论

本决策不代表"原生 CUDA 全面不如 Triton"——decode 侧已经证明在特定形状下
（大 batch、长 context）原生 CUDA 更快。这只是一条关于**当前证据强度是否
支持为 prefill 单独投入一套新实现**的范围有限的判断，不是对整个原生 CUDA
方向的评价。
