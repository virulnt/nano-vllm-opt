# W8A8 量化产物格式 v0.1.0

本文描述 nano-vllm 离线 W8A8 量化产物的目录结构与 JSON schema，是导出脚本与 loader
之间的唯一契约。实现见 `myvllm/quant/artifact.py`，校验用例见 `tests/test_quant_artifact.py`。

设计动机与取舍属于上一层，见
`docs/superpowers/specs/2026-07-21-stage3-w8a8-activation-design.md` 第五节；本文只讲格式本身。

## 一、目录结构

```text
<artifact_root>/
  config.json                   HF 模型结构（原样保留）+ quantization_config 摘要
  quant_config.json             nano-vllm W8A8 完整 schema
  model-*.safetensors           qweight / weight_scale / 非量化参数
  model.safetensors.index.json  tensor 到分片的映射
  calibration_manifest.json     数据与算法的可回放信息
  artifact_manifest.json        版本三元组与文件哈希
```

产物目录不可原地修改：换权重必须换目录，运行期不支持热替换。

## 二、张量命名

量化层保存两个张量，沿用 HF 的 Linear 全名作为前缀：

```text
<hf_linear>.qweight       int8  [N, K]
<hf_linear>.weight_scale  fp16  [N]
```

`[N, K]` 是行主序、输出维在前，与 `nn.Linear.weight` 同朝向。这与 W4A16 的 GPTQ 原生
layout（`[K/8, N]`、输出维在 dim 1）方向相反，两者的分片逻辑不能互相套用：W8 的
packed 分片（qkv 的 q/k/v、gate_up 的 gate/up）一律沿 dim 0。

非量化层保持 HF 原名与原 dtype。`lm_head` 默认进入 `ignored_modules`；Qwen3-4B 的
`tie_word_embeddings=true`，源 checkpoint 没有独立的 `lm_head.weight`，它是
`model.embed_tokens.weight` 的共享别名——导出与覆盖检查都不得因此报"缺张量"，也不得
额外复制一份 vocab 权重。

## 三、`quant_config.json`

v0.1 的每个枚举字段只有唯一合法取值，未知取值、未知字段、未知版本一律拒绝。

| 字段 | v0.1 唯一取值 | 说明 |
|---|---|---|
| `format_version` | `"0.1.0"` | `MAJOR.MINOR.PATCH` |
| `quant_method` | `"int8_w8a8"` | |
| `weight_granularity` | `"per_channel"` | per output channel |
| `act_granularity` | `"per_token"` | 运行期动态 |
| `zero_point` | `false` | 对称量化 |
| `pack_format` | `"row_major_int8"` | |
| `weight_scale_dtype` | `"float16"` | 落盘的 `weight_scale` |
| `activation_scale_dtype` | `"float32"` | 运行期产生，不落盘 |

权重 scale 与激活 scale 用两个字段分别声明，不合成一个含糊的 `scale_dtype`：这两条
契约的演进节奏不同，合并后"改了 A scale 精度"在产物里将无迹可寻。

三个列表字段：

- `ignored_modules`：完全不量化、按原 dtype 保存；
- `fallback_modules`：逐层保留 FP 权重并走 FP 路径；
- `producer_fusion`：runtime 可以走融合入口的能力声明，取值限于
  `rmsnorm_qkv`、`rmsnorm_gate_up`、`silu_mul_down`。

`ignored_modules` 与 `fallback_modules` 不得相交，否则运行期无法判定路径。fallback 若
命中 q/k/v 任一成员，必须扩展到整个 qkv packed group，gate/up 同理——合并模块内部不允许
混合 dtype。

## 四、`artifact_manifest.json`

```text
format_version
model_version / quant_version / kernel_version    版本三元组，缺一不可
source_model / source_revision
created_at
files[]  = { name, size_bytes, sha256 }
```

三元组是回滚的最小单位：只换权重而复用旧 kernel profile 或旧 CUDA graph 是明确禁止的。

`files[]` 里的 `name` 是相对根目录的 POSIX 路径，不得为绝对路径、不得含 `..`。
`artifact_manifest.json` 不把自己写进 `files`——自引用哈希永远算不出稳定值。

校验顺序是"先 size 后 sha256"：GB 级 safetensors 上能省一次全量读取，且"大小都不对"比
"hash 不对"更直接地指向下载截断或写错文件。

## 五、`calibration_manifest.json`

只记录"重跑一遍需要什么"：`method`、`alpha`、`dataset_name`、`dataset_fingerprint`、
`num_samples`、`seq_len`、`seed`、`source_model`、`source_revision`、`created_at`。

激活统计量本身不进产物：它体积大、与最终权重强相关，放进来会让产物无法被独立校验。

这些字段不是只检查“有没有”：`method`、数据集和源模型字段必须是非空字符串；
`dataset_fingerprint` 必须是 64 位小写 SHA256；样本数和序列长度必须是正整数且不能用
JSON boolean 冒充整数；`seed` 必须是真正的整数；`created_at` 必须是带时区的 ISO-8601
时间。缺少任何一项都会让校准无法跨进程、跨机器回放，因此读取时直接 fail-fast。

## 六、版本兼容

`MAJOR` 不同即不兼容；`MINOR` 更高表示存在本 loader 不认识的新能力（例如后续可能加入的
`rotation` 元数据）。两种情况都必须 fail-fast，不得忽略未知语义继续加载——静默降级会
让一个"看起来能跑"的进程输出错误权重的结果。

## 七、JSON 写入约定

所有 JSON 走 `dump_canonical_json()`：UTF-8、key 排序、拒绝 NaN/Inf、末尾换行、同目录
临时文件 + fsync + rename 原子替换。字节稳定是硬要求——manifest 的哈希与结果文件的 diff
都建立在"同一内容必然产出同一字节"之上。
