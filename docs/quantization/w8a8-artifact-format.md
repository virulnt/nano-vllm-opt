# W8A8 compressed-tensors 产物契约

本文描述 nano-vllm 正式 W8A8 引擎能够加载的实际产物，而不是自研序列化格式。
离线量化由 llm-compressor 完成，产物遵循 compressed-tensors `int-quantized`；
模型构造前的严格检查见 `myvllm/quant/compressed_tensors.py`，通用 JSON/manifest
工具见 `myvllm/quant/artifact.py`。

## 一、目录角色

```text
<artifact_root>/
  config.json                   HF 模型结构 + compressed-tensors quantization_config
  model.safetensors             单文件权重；或使用下方分片形式
  model-*.safetensors           分片权重
  model.safetensors.index.json  可选，tensor 到分片的映射
  tokenizer* / generation*      HF tokenizer 与生成配置
  recipe.yaml                   llm-compressor 配方记录（由导出工具生成）
  artifact_manifest.json        nano-vllm 可选 sidecar：版本三元组与文件哈希
```

加载契约只由 `config.json.quantization_config` 与 safetensors header 决定。
`artifact_manifest.json` 不改变权重语义；它存在时必须通过完整性校验，缺失时 loader
发出告警但仍可加载符合标准契约的产物。

项目不使用 `quant_config.json`，也不接受 `quant_method="int8_w8a8"`。

## 二、支持的 quantization_config

当前实现有意只支持一个窄集合，未知语义直接 fail-fast：

```json
{
  "quant_method": "compressed-tensors",
  "format": "int-quantized",
  "quantization_status": "compressed",
  "ignore": ["lm_head"],
  "config_groups": {
    "group_0": {
      "format": "int-quantized",
      "targets": ["Linear"],
      "weights": {
        "num_bits": 8,
        "type": "int",
        "symmetric": true,
        "strategy": "channel",
        "dynamic": false
      },
      "input_activations": {
        "num_bits": 8,
        "type": "int",
        "symmetric": true,
        "strategy": "token",
        "dynamic": true
      }
    }
  }
}
```

硬约束：

- 全局恰好一个 config group，目标必须是全部 `Linear`；
- 权重为静态、对称、per-output-channel W8；
- 激活为运行期动态、对称、per-token A8；
- `lm_head` 必须忽略；
- 当前正式 W8A8 仅支持 `tensor_parallel_size=1`；
- `Config` 发现该产物时自动选择 `quantization="w8a8"`；显式传入其他模式直接报错。

## 三、张量契约

每个量化 Linear 使用 compressed-tensors `int-quantized` 的直接张量：

```text
<hf_linear>.weight        int8   [N, K]
<hf_linear>.weight_scale  float  [N] 或 [N, 1]
```

`N` 是输出维，`K` 是输入维。loader 将 scale 归一化成内部连续 FP32 `[N]`，
不会重新量化权重，也不会把整层反量化成浮点权重。

Qwen3 的 `q_proj/k_proj/v_proj` 在运行时合并为 `qkv_proj`，
`gate_proj/up_proj` 合并为 `gate_up_proj`。严格 loader 按源张量逐段写入目标模块，
并核对：

- 预期的 7 个 Linear/层全部具有 `.weight` 与 `.weight_scale`；
- 权重必须是 int8 且 shape 与模型结构一致；
- scale 必须是浮点且元素数等于输出通道数；
- norm、embedding 与其他非量化参数必须保持浮点；
- 不允许缺失、多余或跨文件重名 tensor。

## 四、两阶段加载

### 4.1 构造前 inspect

`inspect_quant_artifact(path, tensor_parallel_size=1)` 只读取 JSON、safetensors header
和可选 manifest，不物化完整权重。它返回不可变 `QuantArtifactMetadata`，并在 GPU
参数分配前拒绝：

- 不支持的量化方法、格式、位宽、粒度或 dynamic/symmetric 语义；
- 不支持的模型结构或 TP 配置；
- tensor 的 dtype、shape、集合或分片重复错误；
- manifest 登记文件的缺失、大小变化或 SHA256 不一致。

### 4.2 严格 load

`load_model(model, path, metadata=...)` 只读取 inspect 确认过的文件和 tensor 集合。
若 inspect 后目录发生变化，或任何源 tensor 不能唯一映射到模型参数，加载立即失败；
不存在“尽量加载剩余权重”的半成功状态。

## 五、可选 artifact_manifest.json

项目 sidecar 的字段为：

```text
format_version
model_version / quant_version / kernel_version
source_model / source_revision
created_at
files[] = { name, size_bytes, sha256 }
```

版本三元组用于把 checkpoint、量化方案与 kernel/profile 绑定为一个可回放单元。
`files[].name` 必须是产物根目录内的相对 POSIX 路径，不能包含 `..`；
manifest 不能把自身列入 `files`，避免自引用哈希。

校验先比较文件大小，再计算 SHA256。这样既能快速识别下载截断，也能在大小相同但内容
被修改时 fail-fast。

## 六、校准与结果记录

`CalibrationManifest`、规范化 JSON/JSONL 写入和 benchmark `RunManifest` 是实验可回放
工具，不是模型加载协议。它们记录数据集指纹、样本数、seed、环境和命令；不得把缺少
实验 manifest 误写成“模型格式不兼容”，也不得用这些 sidecar 覆盖
compressed-tensors 的标准量化语义。

## 七、兼容与失败策略

- 正式引擎只支持上述精确子集，不猜测未知字段的等价含义；
- `pack-quantized`、W4、非对称权重、静态激活或非 token 激活粒度均拒绝；
- kernel/profile 不兼容时只能禁用由 profile 控制的 producer fusion，不能运行期
  反量化权重并静默回退到 FP；
- 切换 artifact 或 dispatch profile 后必须重建 CUDA graph。

相关测试：

- `tests/quantization/test_w8a8_loader.py`：标准契约、header 覆盖、构造前失败与严格加载；
- `tests/quantization/test_compressed_tensors_layout.py`：标准布局转换；
- `tests/quantization/test_quant_artifact.py`：可选 manifest 与规范化 JSON；
- `tests/quantization/test_quant_dispatch.py`：artifact/profile/runtime 绑定。
