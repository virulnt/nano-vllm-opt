# EAGLE-3 Stage B 门禁重测与 T4b 根因

## Conclusion

**T4b 定位到两处实现缺陷，修复后 top-1 门禁由失败转为通过。** 基线（Stage A 实现）
在 GSM8K 与 wikitext 合计为 474 / 1,523 = **0.3112**，低于
[Stage B 设计](../../../.superpowers/specs/2026-08-19-eagle3-stage-b-engine-integration-design.md)
预先固定的 0.35 门槛。两处缺陷都是「本仓库的取值与训练该 checkpoint 时的取值不一致」，
修复后同一门禁为 540 / 1,523 = **0.3546**，越过门槛。

| 缺陷 | 本仓库原取值 | 训练该 checkpoint 时的取值 |
|---|---|---|
| draft head RoPE base | `1000000`（读 checkpoint 的 `rope_theta`） | `10000`（AngelSlim 两侧都不传 `base`，落在默认值） |
| target 特征 tap（层输入） | `{2, 18, 33}`（sglang 惯例 `{2, N//2, N-3}`） | `{2, 18, 34}`（AngelSlim `{2, (N+1)//2, N-2}`） |

**Stage B 仍按用户指示保持停止**，未进入 T5–T11，也未运行接受长度的
`ngram × eagle3 × temperature∈{0,1}` 矩阵。门禁通过只解除了「实现/配对缺陷」这一项
停止理由，是否启动 Stage B 由用户裁决——余量很薄（0.3546 对 0.35），且 wikitext
分支并未改善，见 Limitations。

## Setup

- 目标模型：本地 `Qwen3-4B`；draft checkpoint：本地 `Qwen3-4B_eagle3`；`K=4`。
- 执行路径：`enforce_eager=True` 的单序列 teacher forcing；非引擎 EAGLE-3 探测，
  不涉及 W8A8、INT8 KV、CUDA graph 或 scheduler。
- GPU：NVIDIA GeForce RTX 4070 SUPER；CUDA 12.8；驱动 610.57.04；
  PyTorch 2.10.0+cu128；Triton 3.6.0；`git_revision` `a2c5c66`。
- seed：0；warmup：0；每格一次运行。完整 revision、脏文件、数据指纹与命令在各
  manifest 中。

指标对每个真实位置 `p` 比较：EAGLE draft 以 `(fused[p-1], token[p])` 生成的真实
词表 top-1，与 target 在 `p` 的 top-1 是否相同。它不经过采样或拒绝采样，故不受
温度和 accept-length 样本结构影响。

## Results

| 配置 | GSM8K | wikitext | 合计 / 门禁 |
|---|---:|---:|---:|
| 基线：tap `{2,18,33}` + RoPE base `1e6` | 428 / 1,361 = 0.3145 | 46 / 162 = 0.2840 | **474 / 1,523 = 0.3112，失败** |
| 只改 RoPE base 为 `1e4`（tap 仍 `{2,18,33}`） | 460 / 1,361 = 0.3380 | 未测 | 单因子消融，不构成门禁 |
| 只改 tap 为 `{2,18,34}`（base 仍 `1e6`） | 466 / 1,361 = 0.3424 | 未测 | 单因子消融，不构成门禁 |
| 两项都改（当前实现默认） | 496 / 1,361 = 0.3644 | 44 / 162 = 0.2716 | **540 / 1,523 = 0.3546，通过** |

基线的位置分桶为：GSM8K 的 `1–31` 为 184 / 741 = 0.2483、`32–127` 为
244 / 620 = 0.3935；wikitext 的 `1–31` 为 42 / 151 = 0.2781、`32–127` 为
4 / 11 = 0.3636。修复后 GSM8K 为 `1–31` 0.3009、`32–127` 0.4403；wikitext 为
`1–31` 0.2649、`32–127` 0.3636。两个 wikitext 高位桶样本都过小，不能单独解释。

同一条命令重跑两次，GSM8K 合计 496 / 1,361 稳定，但有一个位置在 `1–31` 与
`32–127` 桶之间移动（222/274 与 223/273）。bf16 下近似打平的位置会因非确定性
求和顺序翻转，分桶数字应按 ±1 个位置读取。

## Attribution

不适用。本报告是正确性门禁，未测量延迟、吞吐、显存或 draft 递推占比。

### 缺陷一：draft head 的 RoPE base

AngelSlim 训练侧 `train/models/draft/llama_eagle3.py` 的 `_init_rope` 与推理侧
`inference/.../draft/llama3_eagle3.py` 的 `_init_rope` 都调用
`LlamaRotaryEmbedding(head_dim, max_position_embeddings=...)` 而**不传 `base`**，
因此两侧实际都用该类默认的 `base=10000`；推理侧还多一层原因——其 `Eagle3Config`
的 `__init__` 根本不保存 `rope_theta`，`hasattr(config, "rope_theta")` 为 False。
checkpoint `config.json` 里的 `rope_theta: 1000000` 与 AngelSlim 训练配置
`configs/qwen3-4b-eagle3.json` 里的同名字段都是从 target Qwen3-4B 抄下来的惰性
字段，其代码从未读取。本仓库原实现照 `config.rope_theta` 建表，使 draft 的注意力
运行在训练时没出现过的位置编码上。

该缺陷是 draft token 与上游不一致的直接原因，定位过程为：逐组件对拍显示
`attn_in`、`q/k/v_proj` 输出在 fp32 下逐位一致，而持久 KV 中**最新写入的 key 行**
从位置 1 起发散（位置 0 因 `cos=1, sin=0` 恰好掩盖了差异）；进一步捕获两侧实际
使用的 cos 行，发现频率表本身不同，两个 rope 模块的 `base` 分别是 `1e6` 与 `1e4`。

### 缺陷二：target 特征 tap 的高层层号

AngelSlim 训练侧 `train/models/target/target_model_wrapper.py` 的
`get_hidden_states_and_logits` 在未显式指定时用
`aux_hidden_states_layer_ids = [1, len(hidden_states)//2 - 1, len(hidden_states) - 4]`，
再统一加 `embed_offset = 1`。HF `output_hidden_states` 长度为 `N+1`，代入即
下标 `[2, (N+1)//2, N-2]`，对 36 层的 Qwen3-4B 是 `[2, 18, 34]`；HF 的
`hidden_states[k]` 就是第 `k` 层的输入，与本仓库的取样点定义一致。训练脚本
`scripts/speculative/train_eagle3_online.sh` 指向的
`configs/qwen3-4b-eagle3.json` 没有 `aux_hidden_states_layer_ids`，因此该
checkpoint 走的就是这个默认值。

本仓库原用 sglang `Qwen3Model` 的 `{2, N//2, N-3}`，高层 tap 比 AngelSlim 早
一层。低层与中层在 36 层下恰好重合，只有高层 tap 错位。`hidden_states + residual`
的取法两边一致，这一层没有分歧。

### 与上游 draft token 的对拍

对 [AngelSlim v0.2.0](https://github.com/Tencent/AngelSlim/tree/eafed3e5be164cb282ef17a013f9d66cd0d0bf92)
（commit `eafed3e5be164cb282ef17a013f9d66cd0d0bf92`）的 draft 源码做同一条 17-token
英文输入的逐位置单链对拍：修复前 3 / 16 个 draft 真实词表 token 不同
（match rate 0.8125），修复后为 1 / 16（0.9375）。

剩下那一个位置是 bf16 舍入级差异，不是结构性差异，依据是一项 scratchpad 诊断
（未入仓库，故下面 Reproduction 不含其命令）：在 fp32 下、两侧 RoPE position 对齐、
并绕开下述 `RMSNorm` 原地缺陷后，两套实现的 midlayer 输出最大相对差
2.3e-7，16 个位置的 draft top-1 **全部一致**；同一诊断在 bf16 下最大相对差
2.5e-3，仅在近似打平的位置翻转。作为对照，上游自身的批式与增量两条路径最大
绝对差 1.0 且 argmax 无分歧，说明该量级的差异不足以解释修复前的 3 / 16。

## Quality-Correctness

贪心 `rejection_verify` 已有 CPU 单测覆盖全对、首次错、部分对与空 draft；这只证明
`temperature=0` 的验证规则无损，不证明 EAGLE draft 正确。这里的 top-1 指标正是
用于隔离后者。

新增回归覆盖：`tests/speculative/test_eagle3_tap_indices.py` 用独立复算的
AngelSlim 表达式钉住层号公式与 Qwen3-4B 的具体取值 `(2, 18, 34)`，并显式区分于
sglang 惯例；`tests/speculative/test_eagle3_model.py` 用解析式独立复算 cos 表，
确认 draft 用 `base=10000` 而非 `config.rope_theta`，且该 base 仍可显式覆盖。

已覆盖：delta 与 input-layernorm tap 表示均明显弱于完整残差流（在同一批 GSM8K
前六题的 342 个位置上，完整残差流 122 / 342 = 0.3567，仅 `hidden_states`
5 / 342 = 0.0146，过 `input_layernorm` 48 / 342 = 0.1404；该批次用 tap
`{3,19,34}`，只可组内比较）；带非空持久 KV 的 RoPE 整体平移不变性由 CPU 单测
覆盖，AngelSlim 对拍中 position 统一减一也不改变结论。

未覆盖：accept-length、端到端输出无损性、W8A8 与 INT8 KV 兼容性，以及与
checkpoint 同期（早于 v0.2.0）的 AngelSlim revision 或 sglang 的对拍。

## Limitations

- 门禁余量很薄：0.3546 对 0.35，只多 7 个位置。合计口径下单个 prompt 的抖动
  不至于翻转结论，但这不是一个有安全边际的通过。
- wikitext 分支从 0.2840 降到 0.2716（46 → 44 个匹配，共 162 个位置）。样本
  太小，无法判断是真实回退还是噪声；门禁按设计只在合计口径上裁决，不得据此
  单独宣称 wikitext 变好或变坏。
- wikitext 使用仓库内固定样本的六个不重叠句子；GSM8K 使用 test 集按 seed 0 抽取的
  24 题。两组只可按上述合计门禁使用，不得外推为任务质量。
- 单因子消融（只改 base、只改 tap）只跑了 GSM8K，没有对应的 wikitext 数据，
  因此两行不能拼成合计门禁。
- 两处修正都以「训练该 checkpoint 的代码」为事实源，而非某个通用惯例。换用
  按其它 recipe（例如 sglang）训练的 EAGLE-3 head 时，两处取值都必须重新按那份
  训练代码确认；`Eagle3DraftModel` 的 `rope_theta` 参数就是为此保留的显式入口。
- 本结果不比较 EAGLE-3 与 ngram 的接受长度或性能，因而不支持任何性能结论。

### 排障中发现的独立缺陷（未修复）

`myvllm/layers/layernorm.py` 的 `RMSNorm` 在 **fp32 输入 + eager** 下会原地改写
调用方张量：`x = x.float()` 对已是 fp32 的输入返回同一张量，随后的 `mul_` /
`add_` 直接落在调用方的内存上；`add_rms_forward` 还会让返回的 `residual` 与
返回的输出别名。实测（`TORCH_COMPILE_DISABLE=1`）：fp32 下输入被改写、residual
与输出同址；bf16 下两者都不发生，因为 `.float()` 产生了拷贝。

影响范围：生产路径是 bf16，且 `torch.compile` 的 functionalization 会消解这些
原地写，因此**当前没有已知的生产期错误**。但 `tests/conftest.py` 强制
`TORCH_COMPILE_DISABLE=1`，CPU 单测又默认 fp32，意味着涉及 `RMSNorm` 的 CPU
用例（包括 `tests/speculative/test_eagle3_model.py` 里走 `_midlayer_step` 的
几条）算的是被污染的中间量，不能当作生产数值的证明。这也是上面 fp32 等价性
诊断必须先绕开该缺陷的原因。

该缺陷与 T4b 无因果关系，涉及所有模型共用的核心层，故本次未一并修改。

## Reproduction

```bash
# 门禁两格（当前实现默认即 tap {2,18,34} + RoPE base 1e4）
uv run python scripts/eagle3_offline_probe.py \
  --model ~/huggingface/Qwen3-4B \
  --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
  --metric top1 --prompt-set gsm8k --num-prompts 24 --seed 0 \
  --output data/eagle3-stage-b-gate/top1-gsm8k-angelslim-aligned.json

uv run python scripts/eagle3_offline_probe.py \
  --model ~/huggingface/Qwen3-4B \
  --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
  --metric top1 --prompt-set wikitext --num-prompts 6 --seed 0 \
  --output data/eagle3-stage-b-gate/top1-wikitext-angelslim-aligned.json

# 与上游 draft token 对拍；AngelSlim v0.2.0 commit eafed3e5be164cb282ef17a013f9d66cd0d0bf92
uv run python scripts/eagle3_upstream_compare.py \
  --model ~/huggingface/Qwen3-4B \
  --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
  --angelslim-source /tmp/AngelSlim-v0.2.0 \
  --output data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare-aligned.json

# 单因子消融：只改 RoPE base（把 tap 显式退回基线的 {2,18,33}）
uv run python scripts/eagle3_offline_probe.py \
  --model ~/huggingface/Qwen3-4B \
  --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
  --metric top1 --prompt-set gsm8k --num-prompts 24 --seed 0 \
  --tap-indices 2,18,33 --tap-source input \
  --output data/eagle3-stage-b-gate/top1-gsm8k-taps-2-18-33.json
```

「只改 RoPE base」一行可由上面最后一条命令在当前工作树复现（实测 460 / 1,361，
与排障期 scratchpad 覆盖脚本的数字一致）。基线行与「只改 tap」一行依赖修复前的
RoPE base，当前工作树没有对应的命令行开关，无法逐字重现；它们的原始数据与
manifest 保留在 Artifacts 中，作为修复前后的对照证据。

## Artifacts

修复后：

- `../../../data/eagle3-stage-b-gate/top1-gsm8k-angelslim-aligned.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-angelslim-aligned.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-wikitext-angelslim-aligned.json`
- `../../../data/eagle3-stage-b-gate/top1-wikitext-angelslim-aligned.manifest.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare-aligned.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare-aligned.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-2-18-33.json`（只改 RoPE base 的消融）
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-2-18-33.manifest.json`

修复前基线与 T4b 扫描：

- `../../../data/eagle3-stage-b-gate/top1-gsm8k-baseline.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-baseline.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-wikitext-baseline.json`
- `../../../data/eagle3-stage-b-gate/top1-wikitext-baseline.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34-hidden-6.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34-hidden-6.manifest.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34-input-norm-6.json`
- `../../../data/eagle3-stage-b-gate/top1-gsm8k-taps-3-19-34-input-norm-6.manifest.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare.manifest.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare-position-minus-1.json`
- `../../../data/eagle3-stage-b-gate/angelslim-v0.2-draft-compare-position-minus-1.manifest.json`
