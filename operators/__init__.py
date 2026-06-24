"""独立算子实现与三 backend 对照入口。

`operators/` 是 attention 与 producer-fused quantization 这两类算子的**实现事实源**；
`myvllm/` 只负责引擎接线（调度、KV 生命周期、层组装）。这样拆分是为了让每个算子都能
脱离引擎单独对拍和测速——`operators/*/test.py` 证明算法本身正确，`tests/` 证明引擎确实
走到了这条路径，两者职责不重叠。

本包不搬空 `myvllm/kernels/`：GEMM、KV store/dequant、W4A16 与 Marlin 仍在原处。
"""
