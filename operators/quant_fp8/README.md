# quant_fp8 —— 独立探索，未接入本项目引擎

本目录是从另一个项目迁移进来的 FP8 GEMM 探索性实现，**不是** nano-vllm-opt 的
W8A8 FP8 运行时后端，`myvllm/quant/backend.py` 不引用本目录任何符号。真正接入
引擎的 FP8 GEMM 后端是 `operators/gemm_fp8/`（见其 `__init__.py` 与
`.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §6）。

## 为什么没有直接采用

两个原因，都不是代码质量问题：

1. **硬件目标不同**：`cutlass_fp8/gemm_fp8_sm90_v1.cu`、`v2.cu`、`cute/kernel.py`
   与 `triton/kernel.py` 的 DEV_LOG 都是在 **H20（Hopper, SM90）** 上开发和实测的
   （WGMMA 指令、TMA、DeepGEMM 对比数据均针对 SM90）。本项目目标硬件是
   **RTX 4070 SUPER（Ada Lovelace, sm_89）**，没有 WGMMA 指令；CUTLASS/CuTe 两个
   backend 需要针对 Ada 重新做 collective builder 才能跑，不是配置项能切换的。
2. **量化粒度不同**：本目录实现的是 Per-Tensor（整张量一个 scale）与 Per-Block
   （沿 K 每 128 元素一组）两种方案。本项目的 W8A8 FP8 路径固定
   **per-token（激活）× per-channel（权重）**——这是 Commit 0A 用真实
   `llm-compressor FP8_DYNAMIC` 产物实测出的粒度，`myvllm/quant/scheme.py` 的
   `QuantScheme` 匹配表按此建立。Per-Block 恰好是 spec 明确列为非目标并显式拒绝
   的 `FP8_BLOCK` 方案（`match_execution_plan` 会主动报错，不是能力缺失）。

## 已经吸收的部分

`operators/gemm_fp8/triton/kernel.py` 的设计参照并核实过本目录 `triton/kernel.py`
的两条经验：

- FP8 张量必须以 `torch.float8_e4m3fn` 原生 dtype 直传 `tl.load`/`tl.dot`，不能先
  cast 成 FP16（DEV_LOG 记录的 H20 上 HMMA 退化教训）——已采用。
- "B 用 `(N,K)` + `tl.trans` 比 `(K,N)` 直存快 3×" 是相对 DeepGEMM 风格基线的 H20
  实测，**不能**直接当作在 sm_89 上、相对本仓库已用的 stride 隐式转置写法也成立的
  结论——已在本卡上独立对比验证，两种写法吞吐差异在 1% 噪声内、结果逐位一致，因此
  `operators/gemm_fp8/` 沿用与 INT8 版一致的隐式转置写法，未采纳 `tl.trans`。

## 如果未来需要 Hopper 或 per-tensor/per-block 路径

本目录可以作为起点，但需要：按 Ada 架构重写 CUTLASS collective builder；或者
明确本项目要支持 Hopper 部署目标后，把这里的方案重新接入 `myvllm/quant/scheme.py`
的匹配表（目前会被显式拒绝）。这两件事都不在当前 spec 范围内。
