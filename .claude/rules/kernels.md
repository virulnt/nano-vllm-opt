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

# Kernel 与数值正确性规则

- optimized kernel 的 oracle 不得复用同一 kernel、helper 或数据布局，优先 PyTorch FP32/FP64
  或直接公式；覆盖全零、常量、极值、outlier、极小 scale、非对齐 shape 与非整除块边界。
- 中间累加走 FP32；CUDA 比较前同步；误差门限写明来源。
- CUDA extension 一律经 `operators/common/jit.py` 的 `LazyCudaExtension` 惰性加载（进程级单例、
  按当前设备 arch 编译）；缺 CUDA、架构不足或找不到 CUTLASS 头时显式报错，新算子族不另写加载器。
- 测试要能说明实际执行路径：dtype、KV 路径、prefill/decode、eager/CUDA graph、fused 或独立 oracle。
- `@triton.jit` 内不放长 docstring：shape、layout、opmath、程序映射与 mask 中性值写在 wrapper
  或模块注释，kernel 体内只在真实阶段边界留短标题；`tl.constexpr` 说明对齐与取值约束。
- autotune config 注释只写 shape / 硬件约束，不写未验证的性能结论。

## 数值缺陷排查

按 `superpowers:systematic-debugging` 执行，本仓库补充：缩小到最小 shape、固定 seed；用
`compute-sanitizer` 查越界与竞态，用 profiler 定位热点；不放宽断言、不加 try/except、不调大
tolerance 掩盖问题；回归测试先在修复前确认失败，再验证修复后通过。
