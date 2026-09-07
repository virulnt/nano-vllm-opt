---
paths:
  - "operators/**/*.cu"
  - "operators/**/*.cuh"
  - "operators/**/*.cpp"
  - "operators/**/*.h"
---

# C++ / CUDA 注释与接口规则

本规则补充 `comments.md`；它只约束 native extension、CUDA kernel 与其 binding。注释要让
读者能核对**接口契约、线程映射、内存布局、数值口径和同步安全性**，而不是把 C++ 语法翻译
成自然语言。新增 native 注释统一使用中文和 `//`，中文与代码标识符间留空格并使用半角标点;
导出接口继续使用 Doxygen `///`。

## 文件与公开接口

- 每个 `.cu` / `.cuh` 文件头说明职责、上游实现或论文的实际复用边界、支持的 backend 与
  明确拒绝的路径；不要把上游的前缀缓存、调度或算法说成项目原创。
- 对 pybind 暴露的函数用 Doxygen `///` 说明输入 / 输出的 shape、dtype、layout、device、
  当前 CUDA stream、原地副作用、错误条件和 CUDA graph 限制。binding 名称、Python wrapper
  和 C++ 签名必须一致。
- 参数、局部张量 / 指针在定义附近标注布局。常用记号为 `[M, K]`、`[N, K]`、
  `[num_blocks, block_size, kv_heads, head_dim]`；若需要连续或对齐，写出 stride、字节数和
  对齐条件，而不是只写“contiguous”。
- warp/block 归约与 activation 量化数值契约放在 `operators/common/cuda/`（`block_reduce.cuh`、
  `activation_quant_policy.cuh`），各族不复制同类 helper。KV 量化的舍入、最小 scale 与
  非有限值口径是独立契约（`KVInt8Policy` / `KVFp8Policy`），不得改用 activation policy。
  INT8/FP8 共用 kernel 模板时差异只落在 Policy 类型上，互不作为对方的 fallback。
- 公共入口先检查 device、dtype、rank、shape、stride、同卡关系和合法配置；不支持的格式或
  backend 显式 `TORCH_CHECK` / 报错，不能悄悄换到 PyTorch 或另一个 kernel。

## Kernel 必须可审查

每个非平凡 `__global__` kernel 在定义上方写 3--8 行教学式短横幅: 变体名、它替换的
机制或解决的瓶颈、关键映射/布局的一句说明。不要把 grid、tile、mask、dtype、同步逐项列成
清单; 只写读代码前必须知道的差异。相邻变体共享同一映射、布局和同步不变式时, 后者指向
首次说明的 kernel, 只补充自身差异。

函数体内用 `// 阶段 N: ...` 标记真实的 load、layout transform、synchronize、compute、
reduce-or-quantize 和 store 边界。每个 `__syncthreads()`、`__syncwarp()`、异步拷贝 wait 或
collective 紧邻写一句它保护的可见性或 producer-consumer 依赖; 不逐行翻译索引计算。

短横幅和阶段注释合起来必须让读者找到以下事实, 但只在它们不显然或不被共享注释覆盖时写:
线程/warp 映射, 输入输出 layout, 向量化对齐前提, 尾块 mask, FP32 累加和量化/非有限值
口径。标量与向量化分支应说明其数值等价口径, 不能称任何一路为 fallback。
这不是“kernel 不可用时的 fallback”。真正改变执行语义、精度或 backend 的替代路径必须由
`Config` 显式选择或直接失败。

## 性能与证据边界

- 注释可以说明 tile、shared-memory padding、bank swizzle、双缓冲或同步的**原因和约束**；
  不把一次冒烟结果写成普遍性能结论。
- 不用“更快”“最佳”“临时优化”这类不可验证表述。保留 workaround 的硬件 / 编译器条件、
  影响范围和删除条件；有上游 issue 时链接稳定 URL。
- launch 必须使用调用方的当前 CUDA stream；若不能 CUDA graph capture，明确原因并在接口
  层拒绝或隔离，不能隐式落到默认 stream。

## 变更后检查

改 shape、tile、布局、量化数学、同步或 dispatch 时，同步检查 kernel 注释、Doxygen、Python
wrapper、独立 oracle 和错误路径。数值测试遵守 `kernels.md`：oracle 不得复用待测 kernel 或
量化 helper，并覆盖全零、极值、outlier、非对齐 shape 与尾块。
