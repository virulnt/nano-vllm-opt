---
type: 模型组件
title: Qwen3、Qwen3.5 与 Llama 的模型层组件
description: 说明已注册模型、张量并行 Linear、量化 Linear、attention、采样与 Qwen3.5 GDN 层的消费边界及新增模型的完整改动面。
tags: [models, layers, qwen3, qwen35, llama]
openwiki:
  roles: [domain, integration]
  change_kinds: [model, quantization, public-api]
  source_paths: [myvllm/engine/model_runner.py, myvllm/models/qwen3.py, myvllm/models/qwen3_5.py, myvllm/models/llama.py, myvllm/layers/linear.py]
  symbols: [MODEL_REGISTRY, get_model_class, LinearBase, Qwen3ForCausalLM, Qwen3_5ForCausalLM, LlamaForCausalLM]
  test_paths: [tests/engine/test_model_runner_spec.py, tests/basic_correctness/test_lmhead_all_logits.py]
  invariants: [正式 compressed-tensors W8A8 当前仅支持 tp=1。, 预量化 Linear 输入的 scale 必须为同设备连续 FP32。]
  validation_commands: [uv run pytest tests/engine/test_model_runner_spec.py tests/basic_correctness/test_lmhead_all_logits.py -q]
---

# Qwen3、Qwen3.5 与 Llama 的模型层组件

`myvllm/engine/model_runner.py:get_model_class()` 是模型支持面的唯一注册入口：`MODEL_REGISTRY` 当前包含 `Qwen3ForCausalLM`、`Qwen3_5ForCausalLM` 和 `LlamaForCausalLM`。未知 checkpoint `architectures` 立即 `ValueError`。所有模型经 `utils.loader.load_model()` 加载；新增模型不仅要注册类，还要同步 loader 映射、KV 绑定、量化工件预检及真实模型测试。

## 共享层与量化 Linear

- `ColumnParallelLinear` 沿输出维分片；`RowParallelLinear` 沿输入维分片并执行 `all_reduce`。普通和 W8A8 权重的逻辑布局为 `[out_features,in_features]`。
- `LinearBase` 的正式 W8A8 消费约定是 `(a_q[M,K], b_q[N,K], a_scale[M], b_scale[N], out_dtype) -> [M,N]`。A8/权重 payload 为 INT8 或 `float8_e4m3fn`；两个运行时 scale 都是 FP32。`forward_quantized()` 只消费 producer 已给出的 A8，禁止二次量化。
- compressed-tensors W8A8 层构造时断言 `tp=1`。在线 `quantization="int8"` 仅是对照路径，不能将其同正式工件血缘混写，详见[正式 W8A8](../quantization/w8a8.md)。
- W4A16 是另一条模型层消费面：`linear.py` 硬导入 `operators/w4a16/triton/`，并断言 `tp=1`。它不经 compressed-tensors W8A8 的 `QuantScheme` 或 `w8a8_*_gemm_backend` 分派；没有 `w4a16_backend`，Marlin 也已删除。算子契约与变更边界见[算子子系统](../operators/overview.md)。
- `Attention` 接收 token-major `q:[T,Hq,D]`、`k/v:[T,Hkv,D]`，只通过 `Context` 与 KV backend 接触缓存。KV payload/scale/layout 的正本在[分页 KV Cache](../architecture/kv-cache.md)。
- RoPE、RMSNorm、embedding、LM head 和 `Sampler` 是共享基础；采样与投机验证的关系在[投机解码](../engine/speculative.md)。

## 模型特有边界

| 模型 | 特有实现 | 量化与运行时边界 |
|---|---|---|
| Qwen3 | GQA、Q/K RMSNorm、RoPE、`packed_modules_mapping` 合并 q/k/v 与 gate/up | Qwen3 的 producer-fused 量化可向 QKV、gate/up、down 提供 A8；`o_proj` 仍走已物化激活的通用动态量化 |
| Llama | 共享 GQA/RoPE/Linear 基础，但无 Qwen3 Q/K RMSNorm、EAGLE feature 和 Qwen3 producer 语义 | `lm_head` 保持非量化，匹配正式工件 `ignore=["lm_head"]` |
| Qwen3.5 text-only | full attention 与 `Qwen3_5GatedDeltaNet` 交错；GDN 用 `flash-linear-attention`，每请求维护 conv/recurrent state | 仅 TP=1。FP16 KV 配 FlashAttention/256 对齐块，FP8 KV 配 Triton；不支持 INT8 KV、active KV eviction 或 speculative decoding，详见[Qwen3.5 混合状态](../engine/hybrid-qwen35.md) |

Qwen3 的 `return_eagle_features=True` 从固定层输入收集 `[seq,3*hidden_size]` 融合特征；它与 W8A8 producer fusion 互斥，不能把量化中间态当 EAGLE 训练特征。Qwen3.5 的实际 producer fusion 由 `Qwen3_5ForCausalLM.producer_fusion_capability()` 公开：当前 CUDA FP8 仅覆盖 GDN norm 到 `out_proj` 与 attention gate 到 `o_proj`，不覆盖 QKV 或 MLP。

## 新增或修改模型的完整改动面

1. 在 `MODEL_REGISTRY` 注册 checkpoint architecture，并实现模型、权重名映射与 TP shape；注册成功不等于模型可加载。
2. 若支持正式 W8A8，更新 `quant.compressed_tensors._expected_quantized_modules()`、格式/shape 预检和 packed-module 映射。不要把缺失模块或 scale 变成猜测式兼容。
3. 校验 `Hq/Hkv/D`、Attention KV binding、block table/Context 元数据及模型特有 norm/RoPE。混合模型还必须验证 GDN state slot 与前缀/抢占恢复。
4. 需要新的 kernel 时，按[算子子系统](../operators/overview.md)补齐显式后端、oracle、真实 consumer 和测试；不要在层中私自实现失败回退。
5. 分别运行 loader/工件、模型 logits、量化 Linear 与引擎消费测试。内部 kernel 对拍并不能证明实际 `Config -> ModelRunner -> 模型` 路径可达。

```bash
# CPU：注册、模型规格与 logits
uv run pytest tests/engine/test_model_runner_spec.py tests/basic_correctness/test_lmhead_all_logits.py -q

# W8A8 变更时增加工件和 Linear 检查
uv run pytest tests/quantization/test_quantized_linear.py tests/quantization/test_w8a8_loader.py -q
```

Qwen3.5 state、FLA 调用、host checkpoint 或 swap 的改动还须运行[Qwen3.5 页面](../engine/hybrid-qwen35.md)列出的条件性 GPU 测试；普通 Qwen3/Llama 层改动不需要默认执行长时迁移实验。