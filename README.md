# nano-vllm-opt

面向 Qwen3-4B 的 nano-vLLM 推理实现，包含 compressed-tensors W8A8 INT8/FP8 权重、
scale-only INT8/FP8 分页 KV Cache、Triton/CUDA attention 与连续批处理。

## 性能亮点

在 RTX 4070 SUPER 12 GB 单卡上，针对显存受限和长文本推理延迟问题完成量化推理、
KV Cache 管理与 CUDA 算子优化：

1. **低比特量化与 KV Cache 压缩**：打通 W8A8（INT8）权重量化链路，并实现 INT8/FP8
   per-token-head KV Cache 压缩。单卡 KV 容量提升 6.9×（相对 FP16 基线），满足 SLO
   （TTFT p99 ≤ 500 ms 且 TPOT p99 ≤ 30 ms）的最大并发从 8 提升到 16（2×）；量化
   KV 路径在此基础上额外获得约 2× 容量余量，代价是约 26% 的 decode 吞吐开销
   （见下表）。
2. **量化算子融合与缓存复用**：使用原生 CUDA 融合 RMSNorm、SiLU 与动态量化，并将
   KV 反量化融入注意力计算，减少中间张量读写；8K 上下文下算子加速 2.4×，前缀命中
   首字延迟降低 83%–96%（历史测量，见 `results/`，未在本轮消融中重新验证）。
3. **页级 KV Cache 驱逐**：设计基于 Token 重要性的页级驱逐机制，在 KV 写入阶段同步
   完成评分，避免回扫历史缓存；驱逐决策加速 6.8–84.4×，长输入场景单 Token 延迟
   降低 22%（历史测量，见 `results/`，未在本轮消融中重新验证）。

### Serving 消融（真实 GPU 实测）

Qwen3-4B，`attention_backend=cuda` 原生实现，512 输入 + 256 输出 token，并发
1/4/8/16/32/48，`max_num_batched_tokens=8192`（统一固定，避免并发 16 时因
prefill 分块排队产生的假性能瓶颈），`repeats=3`。其中 `+W8A8_FP8` 为本轮 GEMM
修复后按同口径单独重测，其余四条沿用上一轮测量：

| 阶段 | KV 容量(token) | 满足 SLO 最大并发 | 45 tok/s/user 处吞吐 |
|---|--:|--:|--:|
| FP16 基线 | 9808 | 8 | 386 tok/s |
| +W8A8(INT8 权重) | 34832 | 16 | 1583 tok/s |
| +W8A8_FP8(FP8 权重) | 34816 | 8 | 1443 tok/s |
| +INT8 KV | 67552(1.94×) | 16 | 1172 tok/s |
| +FP8 KV | 67552(1.94×) | 16 | 1180 tok/s |

复现命令：`uv run python -m tests.benchmarks.bench_serving --stage ...`
（完整参数见 `tests/benchmarks/bench_serving.py` 顶部 docstring 的 `--stage` 用例）。

说明：

- **SLO 阈值**借用 MLPerf Inference v5.1 Llama3.1-8B Interactive 档口径
  （TTFT 500 ms / TPOT 30 ms），不是 MLPerf 合规声明——本入口不具备 LoadGen
  驱动、精度门槛与 early-stopping 判定。
- **满足 SLO 最大并发**是闭环定并发下的容量读数，不是 goodput；goodput 需要按
  到达率开环加压，本入口没有请求速率这一维。
- **45 tok/s/user 处吞吐**按相邻并发格线性插值读出系统总吞吐，不是某个并发格的
  裸吞吐——裸吞吐随并发单调上升，不能跨配置比较（把 batch 调大总能把它做高，
  代价是单用户变慢）；固定单用户速率取值才是可比口径。
- **+W8A8_FP8 权重**修复后的 decode（TPOT）与 +W8A8(INT8 权重) 几乎相同（同为
  8-bit 权重、带宽受限），45 tok/s/user 处吞吐由 1307 提升到 1443 tok/s；并发 16
  的 TTFT p99 由 729 ms 降至 528 ms，但仍未跨过 500 ms SLO。剩余差距来自 FP8 GEMM
  在该 prefill shape 上慢于 INT8，而不是 decode——这解释了它"SLO 并发低但 iso
  吞吐不低"的表面矛盾：iso-interactivity 吞吐只由 decode 速度决定，不受 TTFT 影响。
- **INT8 KV / FP8 KV** 的 KV 容量优势（1.94×）在本表的并发上限（48）内尚未转化为
  超过 +W8A8 的 SLO 并发上限——需要更高并发或更长上下文才能验证该优势是否能
  转化为 +W8A8 达不到的并发/上下文能力。

## 环境

```bash
uv sync --extra dev
```

## 测试

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

GPU kernel 与 CUDA graph 用例由 `gpu` marker 标记；无 CUDA 时会自动跳过。

## 算子正确性对拍

```bash
uv run python operators/mini_flash_attention/test.py --backends pytorch,triton
uv run python operators/fused_quant/test.py
uv run python operators/fused_quant/quant_test.py
uv run python operators/gemm/test.py --backends pytorch,triton
uv run python operators/kv_cache/test.py --backends pytorch,triton
```

这些入口只做 backend 数值对拍；引擎接线、配置和缓存生命周期由 `tests/` 覆盖。