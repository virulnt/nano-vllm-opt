---
paths:
  - "myvllm/**/*.py"
  - "operators/**/*.py"
  - "benchmarks/**/*.py"
  - "scripts/**/*.py"
  - "tests/**/*.py"
  - "operators/**/*.cu"
  - "operators/**/*.cuh"
  - "operators/**/*.cpp"
  - "operators/**/*.h"
---

# 代码注释规范

全仓库通用纪律。`operators/**/csrc/**` 下的 C++/CUDA 另有专属层（Doxygen 形式、布局标注
排版、kernel 执行模型必写项、mfa 上游血缘边界），见 `cpp-cuda-comments.md`；Triton 侧的
落法见 `kernels.md`。

注释为代码评审者和后续维护者服务，优先解释代码本身无法表达的**原因、约束和边界**，
不追求注释覆盖率，不要求每个私有函数都有长 docstring。两条前置原则：

- **默认读者熟悉领域与本仓库**：vLLM 的分页 KV、continuous batching、Triton 编程模型、
  W8A8/W4A16 的基本定义都不解释，注释只写这份实现特有的取舍与边界。
- **能改代码就不补注释**：靠命名、类型注解、拆函数能表达清楚的，先改代码。注释预算花在
  改不掉的地方——外部约束、硬件行为、上游血缘、反直觉的必要操作。

## 必须说明的内容

- 公共 API、核心类和模块入口：职责、调用契约、副作用、异常与限制；
- tensor 的 shape、dtype、layout、packing、stride、对齐和非整除边界；
- KV block、缩放页、引用计数、CUDA stream/graph 等所有权与生命周期；
- kernel dispatch、fallback 禁止条件、硬件架构和性能适用区间；
- 看似多余但不能删除的同步、拷贝、清零、保留块或数值转换；
- workaround 的原因、影响范围和可删除条件，有外部 issue 时附稳定链接；
- TODO 必须自包含并指向可验收事项，推荐 `TODO(#issue): Remove ... after ...`，
  没有 issue 时也要写清触发条件和删除标准。

Python 公共接口采用 Google-style docstring（`Args:` / `Returns:` / `Raises:` 小节），
**不写 Sphinx/reST 字段**（`:param:` / `:return:` / `:rtype:`）——与 vLLM 的约定一致，
混用两种风格会让同一份代码库出现两种文档产物。类型注解和签名已经清楚时允许一句话；
内部实现使用就地 `#` 注释。Triton/CUDA 热路径优先在模块、wrapper 或对应代码块前说明
shape/layout/opmath，禁止为满足形式把大段 docstring 塞进 JIT kernel body。

## 张量布局标注

多张量代码在**每个张量的定义行右侧**标注形状，相关张量纵向对齐，让读者不必回溯就能比对
维度。这是 CUTLASS/CuTe 的做法，`operators/mini_flash_attention/triton/flash_decode.py`
是仓库内样板。

- 记号：圆括号元组 `(batch, num_heads, head_dim)`，标量写 `()`，需要 stride 时写
  `(B, H):(H, 1)`；不混用 `[...]`、`{...}`。写维度名而非数字，编译期常量除外。
- 存量记号不统一（`[1]` 与 `(BLOCK_N,)` 并存）：改到那一行顺手统一，不发起纯格式提交。

排版细则（对齐列、签名标注、放不下时怎么办）见 `kernels.md` 与 `cpp-cuda-comments.md`。

## 禁止的注释

- 复述代码已表达的动作，或用长注释掩盖糟糕命名/过长函数——解释不清时先重构；
- 作者、修改记录等 Git 已能提供的信息，被注释掉的旧代码；
- “临时优化”“后续处理”“这里很复杂”等不可验证的模糊描述；
- 把上游机制表述为本项目原创（原创性边界见 `CLAUDE.md`「核心不变式」）。

修改行为、shape、布局、配置或生命周期时同步检查邻近注释；发现注释与实现冲突，以
事实源和实测修正，禁止为保留旧注释扭曲代码。
