---
paths:
  - "myvllm/**/*.py"
  - "operators/**/*.py"
  - "tests/**/*.py"
  - "operators/**/*.cu"
  - "operators/**/*.cuh"
  - "operators/**/*.cpp"
  - "operators/**/*.h"
---

# 代码注释规范

注释写代码表达不了的原因、约束和边界，不追求覆盖率；能靠命名、类型、拆函数表达的先改代码。
新增注释用中文，中文与代码标识符间留空格。

## 必须说明

- 公共接口：职责、调用契约、副作用、异常与限制；Python 用 Google-style docstring，不写 Sphinx 字段；
- tensor 的 shape、dtype、layout、stride、对齐和非整除边界：在定义行右侧用 `(batch, num_heads,
  head_dim)` 标注并纵向对齐，样板见 `operators/kv/triton/store_per_token_head.py`；
- KV block、scale 页、引用计数、CUDA stream/graph 的所有权与生命周期；
- 看似多余但不能删的同步、拷贝、清零或数值转换；workaround 的原因与删除条件。

复杂 kernel 与量化流水线用阶段叙事：入口前交代管线与不变量，非平凡阶段前写 `// 阶段 N: ...`
（Python 用 `#`），阶段对应真实的数据或执行边界；同步、barrier、mask 旁写它保护的依赖。

## C++ / CUDA

- pybind 函数用 Doxygen `///` 写清 shape、dtype、layout、device、当前 stream、原地副作用、错误
  条件与 CUDA graph 限制；binding 名、Python wrapper 与 C++ 签名一致。
- 文件头写职责、上游实现的复用边界、支持与拒绝的路径；非平凡 `__global__` 上方写 3–8 行横幅
  （它替换什么、线程映射、关键布局），相邻变体只补差异。
- 公共入口用 `TORCH_CHECK` 校验 device、dtype、shape、stride 与配置，不悄悄换 kernel；launch
  用调用方当前 stream。
- 归约与 activation 量化契约放 `operators/common/cuda/`，各族不复制；KV 量化口径（`KVInt8Policy` /
  `KVFp8Policy`）独立，INT8/FP8 共用模板时差异只落在 Policy 上。

## 禁止

- 复述代码动作；作者、修改记录、被注释掉的旧代码；
- “临时优化”“更快”“最佳”等不可验证的描述，或把一次冒烟的性能数字写进注释；
- 把上游机制写成本项目原创。

改行为、shape、布局或生命周期时同步检查邻近注释。
