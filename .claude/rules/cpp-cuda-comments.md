---
paths:
  - "operators/**/csrc/**"
  - "operators/**/*.cu"
  - "operators/**/*.cuh"
  - "operators/**/*.cpp"
  - "operators/**/*.h"
---

# C++ / CUDA 注释与接口规则

本规则补充 `comments.md`；它只约束 native extension、CUDA kernel 与其 binding。注释要让
读者能核对**接口契约、线程映射、内存布局、数值口径和同步安全性**，而不是把 C++ 语法翻译
成自然语言。

## 文件与公开接口

- 每个 `.cu` / `.cuh` 文件头说明职责、上游实现或论文的实际复用边界、支持的 backend 与
  明确拒绝的路径；不要把上游的前缀缓存、调度或算法说成项目原创。
- 对 pybind 暴露的函数用 Doxygen `///` 说明输入 / 输出的 shape、dtype、layout、device、
  当前 CUDA stream、原地副作用、错误条件和 CUDA graph 限制。binding 名称、Python wrapper
  和 C++ 签名必须一致。
- 参数、局部张量 / 指针在定义附近标注布局。常用记号为 `[M, K]`、`[N, K]`、
  `[num_blocks, block_size, kv_heads, head_dim]`；若需要连续或对齐，写出 stride、字节数和
  对齐条件，而不是只写“contiguous”。
- 公共入口先检查 device、dtype、rank、shape、stride、同卡关系和合法配置；不支持的格式或
  backend 显式 `TORCH_CHECK` / 报错，不能悄悄换到 PyTorch 或另一个 kernel。

## Kernel 必须可审查

每个非平凡 `__global__` kernel 在文件头或定义前写清：

- grid / block 与数据维度、warp 的映射；
- 每线程或每 warp 处理的 tile、输入 / 输出的地址公式和尾块 mask；
- global / shared / register 数据的布局、向量化宽度和对齐前提；
- 归约的中性值、累加 dtype、舍入、量化范围与溢出 / 非有限值处理；
- `__syncthreads`、异步拷贝或 stream 依赖为何所有线程都能安全到达。

同语义的标量与向量化访存分支可以按对齐条件分派；说明它们为何逐位或按指定容差等价。
这不是“kernel 不可用时的 fallback”。真正改变执行语义、精度或 backend 的替代路径必须由
`Config` 显式选择或直接失败。

## 性能与证据边界

- 注释可以说明 tile、shared-memory padding、bank swizzle、双缓冲或同步的**原因和约束**；
  实测数字归 `results/`，只链接对应 benchmark 或 spec，不能把一次冒烟结果写成普遍结论。
- 不用“更快”“最佳”“临时优化”这类不可验证表述。保留 workaround 的硬件 / 编译器条件、
  影响范围和删除条件；有上游 issue 时链接稳定 URL。
- launch 必须使用调用方的当前 CUDA stream；若不能 CUDA graph capture，明确原因并在接口
  层拒绝或隔离，不能隐式落到默认 stream。

## 变更后检查

改 shape、tile、布局、量化数学、同步或 dispatch 时，同步检查 kernel 注释、Doxygen、Python
wrapper、独立 oracle 和错误路径。数值测试遵守 `kernels.md`：oracle 不得复用待测 kernel 或
量化 helper，并覆盖全零、极值、outlier、非对齐 shape 与尾块。
