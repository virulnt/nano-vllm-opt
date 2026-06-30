---
paths:
  - "operators/**/triton/**/*.py"
  - "operators/**/pytorch/**/*.py"
  - "operators/**/*/kernel.py"
  - "myvllm/layers/**/*.py"
  - "tests/kernels/**/*.py"
  - "tests/quantization/test_w4a16_linear.py"
  - "tests/engine/kv_cache/test_dequant_kv.py"
  - "tests/benchmarks/test_dequant_backend.py"
---

# Triton Kernel 与数值正确性规则

## Oracle 独立性

- optimized kernel 的 oracle **不得**复用同一 kernel、同一量化 helper 或同一数据布局。
  `operators/*/pytorch/baseline.py` 这类参考实现只能作参考侧，不能同时被待测路径调用。
- 优先用 PyTorch FP32/FP64 或直接公式在小尺寸上算参考值。
- 输出比较按算法选 `max_abs_error`、`max_rel_error`、cosine similarity 或任务级恢复率，
  并写出实际数值与阈值来源；不能只写“基本一致”。
- 随机测试固定 seed，失败输入保留下来以便复现。

## 必须覆盖的量化边界

全零、常量、极值、outlier、极小 scale、非对齐 shape、非整除块边界、长度为
`block_size` 整数倍与非整数倍两种情形。

## 常见错误面

- shape / stride / alignment 与非整除边界的 mask 处理；
- dtype 与 opmath：中间累加走 FP32，只在最终 store 前回到 BF16/FP16。
  `tests/conftest.py` 设了 `TORCH_COMPILE_DISABLE=1`，其 eager 舍入不等于 Inductor
  生产路径，融合核必须对齐 FP32 opmath，否则量化边界会漂移；
- CPU/CUDA device 混用与异步执行（比较前确认已同步）；
- scale / zero-point 退化（scale 为 0 或极小时的除法）；
- silent fallback：kernel 不可用时必须显式报错，不得悄悄换实现。

## 执行路径标注

每个 kernel 测试都要能说明实际走到哪条路径：BF16/FP16 还是 W8A8；FP16 KV 还是 INT8 KV；
fresh prefill / chunked prefill / prefix hit / decode；eager 还是 CUDA graph；
fused、independent dequant baseline 还是既有 attention kernel。
不能仅凭配置名推断，必要时用断言、计数器或日志证实。

## 注释与布局标注

`comments.md` 是通用纪律，其「张量布局标注」定义记号；这里只补 Triton 侧的落法。

- `@triton.jit` 函数体内不塞长 docstring。shape、layout、opmath 与线程/程序映射写在
  模块顶部或 Python wrapper 的 docstring 里，kernel 体内只留就地 `#`。
- 参数行右侧标注 shape 与 dtype，中间张量在定义行右侧标注形状，记号按 `comments.md` 统一：
  `operators/mini_flash_attention/triton/flash_decode.py` 是现成样板（该文件仍有
  `[1]` 与 `(BLOCK_N,)` 混用的存量，改到那几行时顺手统一）。
- `tl.load` / `tl.store` 的 `mask=` 与 `other=` 必须说明：尾块补的是什么值、为什么该值
  不污染后续归约（例如 `other=-inf` 之于 max、`other=0` 之于 sum）。
- `tl.constexpr` 参数写明取值约束（2 的幂、与 `kvcache_block_size` 的对齐关系、与
  `head_dim` 的整除关系），因为它决定编译特化与非整除边界是否存在。
- `@triton.autotune` 的 config 列表注明筛选依据的 benchmark 入口文件名，**不写实测数字**
  ——数字归 `results/`，注释只引路径（同 `.claude/rules/cpp-cuda-comments.md` §8）。
