---
type: 模型组件
title: Qwen3、Llama 与推理层组件
description: 说明已注册模型、共享张量并行层、量化 Linear、注意力和采样组件及新增模型的完整改动面。
tags: [models, layers, qwen3, llama]
---

# Qwen3、Llama 与推理层组件

`ModelRunner.get_model_class()` 是支持面入口：`MODEL_REGISTRY` 仅注册 `Qwen3ForCausalLM` 与 `LlamaForCausalLM`，checkpoint `architectures` 未命中即 `ValueError`。两者都通过 `utils.loader.load_model()` 加载，Qwen3 的 `packed_modules_mapping` 将 checkpoint 的 q/k/v 合入 `qkv_proj`，gate/up 合入 `gate_up_proj`；新增 architecture 还必须扩展 `quant.compressed_tensors._expected_quantized_modules()`，否则正式 W8A8 工件会在构造前被拒绝。

## 共享层约定

- `ColumnParallelLinear` 沿输出维分片；`RowParallelLinear` 沿输入维分片并 `all_reduce`。普通/INT8 权重逻辑布局为 `[out_features,in_features]`。
- W8A8 Linear 由 `ExecutionPlan` 决定 `x_q` 为 `torch.int8` 或 `torch.float8_e4m3fn [M,K]`，`x_scale` 始终为 `float32[M]`；W4A16 保留 `[K/8,N] int32` packed 权重和 `[K/group_size,N]` scale。
- `Attention` 接收展平 token-major 的 `q:[T,Hq,D]`、`k/v:[T,Hkv,D]`，只经 `Context` 和全局 KV backend 接触缓存；见[分页 KV Cache](../architecture/kv-cache.md)。
- `RMSNorm`、RoPE、embedding/LM head 与 `Sampler` 组成共享推理基础。`Sampler` 从 logits 和每序列温度取 token；投机采样语义见[投机解码](../engine/speculative.md)。

## 模型特有行为

Qwen3 的 GQA `Qwen3Attention` 在无 QKV bias 时对 Q/K 使用 RMSNorm，再施加 RoPE；decoder layer 可消费 RMSNorm/SiLU producer 直接生成的 A8，形成 Qwen3 特有 W8A8 fusion。`return_eagle_features=True` 在三个固定层输入收集融合特征 `[seq,3*hidden_size]`；它与 W8A8 fusion 显式互斥，避免量化中间态被当成 EAGLE 训练时的 FP 特征。

### Qwen3 producer-fused 的量化边界

是否走融合路径仅由构造时的 `qkv_proj.producer_fused` 决定，不按 token 数进行逐层路由。首层 `residual is None` 时，`input_layernorm.forward_quantized(hidden_states)` 返回 A8 `hidden_q`/FP32 `hidden_scale`，并令原 `hidden_states` 成为 residual；后续层将 `(hidden_states,residual)` 一起交给 RMSNorm，返回新的 A8 对和合并后的 residual。QKV projection 仅消费这对 producer A8；attention 输出的 `o_proj` 仍走常规 `RowParallelLinear.forward`，它动态量化 FP 输入而不消费上游 producer A8。

attention 后的 RMSNorm 同样产生 A8/scale/residual，`Qwen3MLP.forward_quantized()` 让 `gate_up_proj` 消费该 A8，`SiluAndMul.forward_quantized()` 再产生 down-projection 的 A8/scale，最后 `down_proj.forward_quantized()` 消费它。不得在这些边界重算或丢弃 scale，不得让 row-parallel all-reduce 绕过 residual 语义，也不得把 `o_proj` 误改为 producer 输入。

`ModelRunner` 在正式 `quantization="w8a8_int8"` 或 `"w8a8_fp8"` 路径创建 CUDA `int64[2,2]` 的 fused/unfused calls/rows 计数。INT8 可绑定 dispatch profile：兼容或无 profile 才启用 fusion，不兼容非严格 profile 禁用它，严格模式提前失败；FP8 当前不接受该 profile，但默认可启用对应的 FP8 producer-fused kernel。warmup/CUDA graph 后会清零计数，只有 benchmark/诊断结束才读取回主机。

Llama 实现同样使用 GQA、RoPE 和共享层，但没有该 Q/K RMSNorm、Qwen3 producer-fused 与 EAGLE feature 语义。两者 `lm_head` 保持非量化以匹配 W8A8 工件 `ignore=["lm_head"]`。

## 新增模型检查表

1. 在 `MODEL_REGISTRY` 注册 architecture 并实现模型、加载映射和 TP shape。
2. 若支持 W8A8，同步扩展严格 artifact validator 的模块集合/shape；不要放宽为猜测 scale 张量。
3. 校验 attention `Hq/Hkv/D`、KV layout 和 block binding；为模型特有 norm/RoPE 写聚焦测试。
4. 用 loader、模型 logits 与量化路径测试验证，而非只让 config 被接受。

```bash
uv run pytest tests/engine/test_model_runner_spec.py tests/basic_correctness/test_lmhead_all_logits.py -q
uv run pytest tests/quantization/test_quantized_linear.py tests/quantization/test_w8a8_loader.py -q
```