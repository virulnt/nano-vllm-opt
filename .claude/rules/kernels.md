---
paths:
  - "operators/**/triton/**/*.py"
  - "operators/**/pytorch/**/*.py"
  - "operators/**/*/kernel.py"
  - "operators/common/**/*.py"
  - "myvllm/layers/**/*.py"
  - "tests/kernels/**/*.py"
  - "tests/quantization/test_w4a16_linear.py"
  - "tests/engine/kv_cache/test_dequant_kv.py"
---

# Triton Kernel 与数值正确性规则

- optimized kernel 的 oracle 不得复用同一 kernel、helper 或数据布局；优先用 PyTorch
  FP32/FP64 或直接公式。
- 覆盖全零、常量、极值、outlier、极小 scale、非对齐 shape、非整除块边界。
- 中间累加走 FP32；CUDA 比较前同步；不可用路径必须显式报错，不能 silent fallback。
- CUDA extension 一律经 `operators/common/jit.py` 的 `LazyCudaExtension` 惰性加载（进程级
  单例、按当前设备 arch 编译）；sources、include、nvcc flag 与最低 compute capability 由
  各族声明，缺 CUDA、架构不足或找不到 CUTLASS 头时显式报错。新算子族不另写加载器。
- 测试必须能说明实际执行路径：dtype、KV 路径、prefill/decode、eager/CUDA graph、fused 或
  独立 oracle。
- `@triton.jit` 内不放长 docstring；在 wrapper 或模块注释中用阶段叙事说明 shape、layout、
  opmath、程序映射和 mask 的中性值，并在 kernel 体内仅为 load / transform / reduce / store 等
  真实边界保留短标题。`tl.constexpr` 必须说明对齐与取值约束。
- autotune config 注释只说明 shape/硬件约束，不把未验证的性能结论写进代码。

## 数值缺陷排查

先按 `superpowers:systematic-debugging` 的四阶段走；以下是本仓库特有的补充。

- 缩小复现输入：最小 shape、最小数据集、单线程、关掉编译优化；随机用例固定 seed。
- 用 `compute-sanitizer` 查越界与竞态，用 profiler 定位热点，不靠猜。
- 不通过放宽断言、加 try/except 或调大 tolerance 掩盖数值问题；误差门限必须写出来源。
- 回归测试先在修复前的代码上跑一次、确认它真的失败，再验证修复后通过。
