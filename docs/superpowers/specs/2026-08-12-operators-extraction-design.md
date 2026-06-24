# 独立 Operators：FlashAttention 与 Producer-Fused Quant

> 状态：**已实施**（2026-08-12；实施记录见 §16）
>
> 日期：2026-08-12
>
> 用户裁决：在仓库根目录新增 `operators/`，按
> `/home/wangjinxi/Projects/gpu-kernel-cookbook/operators/attention/` 的组织方式拆出
> attention 与融合量化算子；`mini-flash-attention` 只迁移核心 CUDA/CuTe 算子，保留
> nano-vLLM 现有 Triton 实现。
>
> 关联设计：
> - `2026-07-04-strip-flash-attn-design.md`
> - `2026-07-21-stage3-w8a8-activation-design.md`
> - `2026-07-23-int8-kv-execution-path-design.md`
> - `2026-07-28-kvcache-block-size-16-design.md`

## 1. Summary

把当前散落在 `myvllm/kernels/` 的 FlashAttention 与 W8A8 producer-fusion 实现抽到仓库
根目录的独立 `operators/` Python package。每个 operator family 按 `pytorch/`、
`triton/`、`cuda/` 分 backend，并提供 operator-local correctness 与 benchmark 入口。

目标结构不是新的推理框架，也不是把全部 `myvllm/kernels/` 一次性搬空：本轮只迁移两类
用户指定的算子，其他 GEMM、KV store、W4A16/Marlin 与通用量化 kernel 继续留在原目录。
完成迁移后，`operators/` 是这两类算子的实现事实源；`myvllm` 生产调用直接 import 新路径，
旧同名模块在过渡期只允许做薄 re-export，确认全仓无旧引用后删除。

```text
nano-vllm-opt
├── myvllm/                       # engine/layer/model integration
├── operators/                    # 独立算子实现与对拍入口
│   ├── attention/
│   └── fused_quant/
├── tests/                        # 引擎与生产路径集成回归
└── benchmarks/                   # 现有正式 benchmark protocol
```

## 2. 已知事实与约束

### 2.1 当前实现边界

| Family | 当前实现 | 生产调用方 |
| --- | --- | --- |
| FP16/BF16 dense/paged decode | `myvllm/kernels/triton_attn.py` | `myvllm/engine/kv_backend.py` |
| split-K dense/paged decode | `myvllm/kernels/triton_flash_decode.py` | 测试、benchmark；当前引擎未直接调用 |
| varlen/paged prefill，含 INT8 paged prefill | `myvllm/kernels/triton_prefill.py` | `myvllm/engine/kv_backend.py` |
| INT8 paged decode | `myvllm/kernels/paged_decode_int8.py` | `myvllm/engine/kv_backend.py` |
| RMSNorm/residual + A8 | `myvllm/kernels/triton_fused_quant.py` | `myvllm/layers/layernorm.py` |
| SiLU-and-Mul + A8 | `myvllm/kernels/triton_fused_quant.py` | `myvllm/layers/activation.py` |

`triton_quant.py` 的通用 per-token A8、`triton_int8_gemm.py`、KV store/dequant、W4A16 与
Marlin 不属于本轮抽取范围。producer-fused quant 仍可调用这些既有组件做生产链路集成，
但不能把它们误写成同一个 standalone operator。

### 2.2 不变式

1. 正式 W8A8 仍只消费 compressed-tensors `int-quantized` 产物；本次只移动运行期算子，
   不改权重格式、loader 或量化血缘。
2. INT8 KV 仍是 per-token-per-KV-head asymmetric uint8；payload 与 `[scale, zero]`
   布局、生命周期和 fresh/prefix/decode 分流不变。
3. `kvcache_block_size` 默认 16，合法值是 2 的幂且 `>=16`。CUDA attention 不能只在
   256-page 上正确。
4. FP32 opmath、最终 FP16/BF16 store、A8 scale 为 FP32、全零行 scale=1.0 等现有数值
   契约保持不变。
5. 不允许 silent fallback。显式选择 CUDA/Triton 后，不支持的 dtype、shape、架构或
   page size 必须在 wrapper 处报错。
6. 所有 CUDA extension 必须使用 PyTorch 当前 CUDA stream；wrapper/kernel 中禁止
   `cudaDeviceSynchronize()`，否则 CUDA graph 与 benchmark 口径都会失真。

### 2.3 外部 CUDA 源现状

`/home/wangjinxi/Projects/cuda/mini-flash-attention` 已包含基于 CUTLASS/CuTe 的 prefill、
decode、GQA、varlen 与 paged KV 核心，但当前工作区有未提交修改。尤其工作树中的
`csrc/mfa/flash.h` 已移除 `q_batch_stride`，而 `api.cpp`、`prefill.cuh`、`decode.cuh`
仍引用该字段。迁移前必须先保存现状并消除这一内部不一致；禁止 reset、checkout 或覆盖
用户改动。

该仓库本地没有 LICENSE。实施可做本地技术迁移，但在向公开仓库发布来源代码前必须核实
上游授权与 attribution；无法核实时停止发布，不得自行假定许可。

## 3. Goals

1. 根目录建立可独立 import 的 `operators` package。
2. attention 与 fused quant 均提供独立 PyTorch oracle、Triton backend 和 CUDA backend。
3. Triton 路径先做纯迁移，迁移前后 API、输出、CUDA graph 与引擎行为不变。
4. CUDA attention 只迁入 `mini-flash-attention` 的核心算子和必要 header，不搬原仓库的
   README、测试、benchmark、IDE 配置、build 产物或二进制。
5. CUDA fused quant 新增与现有 Triton 契约等价的两个 native CUDA kernel。
6. operator-local 测试能独立证明每个 backend 的路径与 correctness；生产集成测试继续
   证明 nano-vLLM 实际走到新路径。
7. benchmark 独立于 correctness，明确区分编译/autotune、warmup 与稳态。
8. 最终全仓生产 import 不再指向已迁移的 `myvllm.kernels.triton_{attn,flash_decode,
   prefill,fused_quant}` 或 `paged_decode_int8`。

## 4. Non-Goals

- 不搬空或重命名整个 `myvllm/kernels/`；未被用户指定的算子不动。
- 不改 `Config.attention_backend` 的现有 `triton` / `flash_attn` 公共语义；native CUDA
  backend 第一阶段只进入 operator-local correctness/benchmark，不直接成为引擎默认后端。
- 不改 KV layout、block table、slot mapping、scheduler、sequence 或 CUDA graph capture
  边界。
- 不给 CUDA attention 增加 INT8 KV 支持。第一阶段 CUDA backend 只支持 FP16/BF16 KV；
  INT8 paged prefill/decode 继续由 Triton 实现。
- 不搬 `flash-attn` 第三方库；它继续只是可选对照。
- 不把 cookbook 的 `ctypes`、手工 `.so` 加载或 host 同步模式复制进生产 package。
- 不在未实测前写性能数字或更新 `results/`。

## 5. Target Layout

目录命名遵循 cookbook 的 operator/backend 分层；复杂 CUDA 核心允许使用 `csrc/`，避免
为追求单文件外观破坏 CuTe 模板边界。

```text
operators/
├── __init__.py
├── attention/
│   ├── __init__.py                 # 稳定公共接口，不在此静默 dispatch
│   ├── pytorch/
│   │   ├── __init__.py
│   │   └── baseline.py             # 独立 dense/varlen/paged oracle
│   ├── triton/
│   │   ├── __init__.py
│   │   ├── decode.py               # 原 triton_attn.py
│   │   ├── flash_decode.py         # 原 triton_flash_decode.py
│   │   ├── prefill.py              # 原 triton_prefill.py
│   │   └── paged_decode_int8.py    # 原 paged_decode_int8.py
│   ├── cuda/
│   │   ├── __init__.py
│   │   ├── kernel.py               # extension 加载、参数校验、Python API
│   │   ├── build.sh                # 显式预编译入口；benchmark 外执行
│   │   └── csrc/
│   │       ├── bindings.cpp
│   │       └── mfa/                # 仅迁入核心 CUDA/CuTe 文件
│   ├── test.py                     # 可直接运行的三 backend correctness
│   └── benchmark.py                # 独立微基准
└── fused_quant/
    ├── __init__.py
    ├── pytorch/
    │   ├── __init__.py
    │   └── baseline.py
    ├── triton/
    │   ├── __init__.py
    │   └── kernel.py               # 原 triton_fused_quant.py
    ├── cuda/
    │   ├── __init__.py
    │   ├── kernel.py
    │   ├── build.sh
    │   └── csrc/
    │       ├── bindings.cpp
    │       ├── rmsnorm_quant.cu
    │       └── silu_mul_quant.cu
    ├── test.py
    └── benchmark.py
```

`test.py`/`benchmark.py` 保持 cookbook 的就近可读性；`tests/` 下仍保留 pytest 集成门禁，
两者职责不同：operator-local test 证明 backend 算法，`tests/` 证明生产接线、配置、
CUDA graph 与引擎路径。

### 5.1 gpu-kernel-cookbook 参考映射

除目录结构外，允许复用 cookbook 中已经验证过的实现模式，但只复用**工程模式与通用
算法骨架**，不照抄不匹配的 dtype、layout、同步方式、阈值或性能结论：

| 目标 | 主要参考 | 可借鉴 | 不可直接照搬 |
| --- | --- | --- | --- |
| attention 总体结构 | `operators/attention/` | `cuda/triton/pytorch/test.py` 的 backend 分层、online softmax、独立 baseline | float32 单头简化、固定 D=64、host 串行 head launch、`cudaDeviceSynchronize()` |
| CUDA/CuTe attention | `operators/attention/{cute,cutlass}/`、`operators/sageattention/` | CuTe wrapper、模板 dispatch、PyTorch extension 组织方式 | SM90 专用路径、SageAttention 的量化格式与外部源码 |
| RMSNorm+quant | `operators/rms_norm/` | warp/block reduction、float4/tail、residual-add RMSNorm、三 backend 对拍结构 | float32-only API、ctypes `.so`、同步 launcher、只产 FP 输出的语义 |
| absmax/scale/量化 | `operators/fp8_quant/` | PyTorch quant oracle、误差指标、test/benchmark 分离 | FP8 dtype、per-tensor/per-block scale 与 CUTLASS GEMM 语义 |
| 通用 reduction | `operators/reduction/` | warp shuffle、block reduce、非整除尾部处理 | 它的独立 reduction 输出与测量阈值 |
| benchmark/test 工具 | 各 operator 的 `test.py`、`benchmark.py` | 就近入口、按 backend 显式调用、shape matrix 展示 | cookbook 的 stdout-only 性能结果和把 CUDA 缺失当成功的宽松 skip |

具体裁决：

- FlashAttention 的 native CUDA 数学核心以 `mini-flash-attention/csrc/mfa` 为主，cookbook
  attention 只补目录、baseline、测试和可读性模式；不得用 cookbook 的教学版 CUDA kernel
  替换 tensor-core/CuTe 核心。
- Fused RMSNorm 的 CUDA reduction 优先参考 cookbook `rms_norm/cuda/kernel.cu`，但必须在
  同一 kernel 内继续完成 model-dtype 舍入、absmax、FP32 scale 与 INT8 store。
- SiLU-and-Mul+quant 在 cookbook 没有等价实现，必须按本项目现有 Triton/Inductor opmath
  契约独立实现；可复用 reduction 与 vectorized load 模式，不能拼接多个 cookbook kernel
  冒充融合实现。
- 参考代码进入本仓库时重写为本项目命名、错误处理、current-stream 与边界契约，并记录
  来源；不得复制生成物、`.so`、benchmark 数字或无关 backend。

## 6. Public API 与能力矩阵

### 6.1 Attention

backend 模块保留现有低层函数签名，family 顶层只做显式命名导出，不根据异常自动换后端：

```python
from operators.attention.triton import (
    triton_decode_attention,
    paged_decode_triton,
    flash_decode_triton,
    paged_flash_decode_triton,
    varlen_prefill_triton,
    paged_prefill_triton,
    paged_prefill_int8_triton,
    paged_decode_int8,
)

from operators.attention.cuda import (
    flash_attn_func_cuda,
    flash_attn_varlen_func_cuda,
    flash_attn_with_kvcache_cuda,
)
```

| 能力 | PyTorch | Triton | CUDA/CuTe |
| --- | --- | --- | --- |
| dense prefill | oracle | varlen | 支持 |
| varlen causal prefill | oracle | 支持 | 支持 |
| paged FP16/BF16 prefill | oracle | 支持 | 支持，必须覆盖 page 16/32/64/256 |
| dense decode | oracle | 单核 + split-K | 支持 |
| paged FP16/BF16 decode | oracle | 单核 + split-K | 支持 |
| paged uint8 KV prefill/decode | oracle | 支持 | 第一阶段明确不支持 |
| MHA/GQA | 支持 | 支持 | 支持 |
| 自定义 softmax scale | 支持 | 支持 | 必须补齐 |

CUDA wrapper 的输入 layout 与现有 mini API 保持 `[B,S,H,D]` / `[total,H,D]`，生产 Triton
decode 原生 `[B,H,D]` 由调用方或薄 adapter 显式加/去 `S=1` 维，禁止 wrapper 根据维度
猜测语义。

### 6.2 Fused Quant

```python
from operators.fused_quant.triton import (
    rmsnorm_quantized as rmsnorm_quantized_triton,
    silu_and_mul_quantized as silu_and_mul_quantized_triton,
)
from operators.fused_quant.cuda import (
    rmsnorm_quantized as rmsnorm_quantized_cuda,
    silu_and_mul_quantized as silu_and_mul_quantized_cuda,
)
```

共同契约：

- 输入 FP16/BF16 CUDA tensor，最后一维连续；前导维展平成 M。
- `rmsnorm_quantized(x, weight, eps, residual=None)` 返回 `(q, scale)` 或
  `(q, scale, residual_out)`；`q=int8`、`scale=float32`。
- `silu_and_mul_quantized(x)` 要求末维为 `2K`，返回 `q[...,K]` 与
  `scale[...] float32`。
- RMSNorm、SiLU 和 mul 在 FP32 opmath 下计算，只在与生产路径相同的位置转回输入 dtype，
  再计算 A8 scale 与 round-to-nearest-even INT8。
- 全零输出行 `q=0, scale=1.0`；不允许 1e-8 在 FP16 下溢。

CUDA RMSNorm kernel 需要完成 residual add、sumsq reduction、norm/weight、absmax reduction
与 INT8 store。CUDA SiLU-and-Mul kernel 第一正确版本允许两遍读取输入以控制 K=9728 时的
寄存器压力，但不能物化完整 FP 激活；后续 register-cache 版本必须作为独立优化而不是
混入 correctness 迁移。

## 7. CUDA Attention 提取边界

从 `mini-flash-attention` 只迁移以下逻辑角色：

- prefill/decode kernel 与必要 CuTe traits/utilities；
- kernel launcher 和最小 `ForwardParams`；
- PyTorch binding 所需的参数校验与 current-stream launch。

明确不迁移：

- 原 `mini_flash_attention/` Python package；
- 原 `tests/`、`benchmark/`、README、scripts、CMakePresets、IDE 配置；
- `build/`、`.so`、`.o`、clangd index；
- 整个 CUTLASS 源码树。

CUTLASS/CuTe 作为显式构建依赖：`operators/attention/cuda/kernel.py` 按顺序查找
`CUTLASS_DIR` 环境变量和项目约定的可选 `third_party/cutlass`，找不到时抛出包含安装方法
的错误。不得硬编码 `/home/wangjinxi/...` 路径，也不得在 import `operators.attention`
时自动编译 CUDA extension。

现有 CUDA 核心固定 `BLOCK_N=64`，而 page size 可以是 16。迁移时必须让 paged 路径
按 page size 选择不跨页 tile（至少 16/32/64 三个特化），或在 tile 内逐 page 重设地址；
只检查输出 finite 的测试不构成验收。page table 必须使用乱序物理 block 与独立 gather
oracle 对拍。

## 8. Packaging 与生产迁移

### 8.1 Packaging

`pyproject.toml` 的 setuptools package discovery 从仅 `myvllm*` 扩为：

```toml
include = ["myvllm*", "operators*"]
```

CUDA extension 是可选构建能力；默认安装和 CPU CI 不编译 CUDA/CUTLASS。Triton 模块仍会
import Triton，因此 operator 顶层 `__init__.py` 不得模块级导入 CUDA extension。

### 8.2 两阶段迁移

**阶段 A：并存与对拍**

1. 新增 `operators/`，复制目标 Triton 源并仅调整 import；
2. 原生产 import 暂不改；
3. operator-local 与现有 pytest 同时跑，证明新旧输出一致。

**阶段 B：切换事实源**

1. `kv_backend.py`、layer、benchmark、test 全部改 import 到 `operators.*`；
2. 原目标模块改成不含实现的薄 re-export；
3. `rg "myvllm\.kernels\.(triton_attn|triton_flash_decode|triton_prefill|triton_fused_quant|paged_decode_int8)"`
   必须只剩兼容性测试或为零；
4. 全量回归后删除薄 re-export。若仓库外仍承诺旧 import，则保留 wrapper 并在 docstring
   标明 deprecated；不得维护两份 kernel body。

`myvllm/kernels/int8_kv_reference.py` 继续承担 KV 量化参考职责，但 attention oracle 移到
`operators/attention/pytorch/baseline.py` 后，它只能 import 新 oracle，不能复制公式。

## 9. Correctness Plan

### 9.1 Attention oracle 与矩阵

主 oracle 是独立 PyTorch FP32 公式/SDPA + 显式 gather，不复用 Triton/CUDA 地址 helper。
必须覆盖：

- dtype：FP16、BF16；
- head dim：64、128（CUDA 其他支持值作为扩展，不阻塞 nano 主线）；
- MHA、GQA；
- causal/non-causal、默认/自定义 scale；
- varlen 不等长 batch、Q/K 长度不同、cached prefix offset；
- dense 与乱序 paged block table；
- page size：16、32、64、256；
- context/query 边界：`1/15/16/17/31/32/33/63/64/65`，以及代表性长上下文；
- decode 单核/split-K、空 split、context length 0 的明确契约；
- contiguous 与 fused-QKV slice 的不同 K/V stride；
- CUDA graph capture/replay；
- uint8 KV 的全零、常量、极值、outlier、极小 scale 和非整除尾部。

每个 backend 测试必须显式调用对应函数，不能通过统一 wrapper 后仅凭参数名推断路径。

### 9.2 Fused quant oracle 与矩阵

- PyTorch FP32 独立公式，不能调用 `quant_per_token` 作为唯一 oracle；可额外与生产链交叉
  验证，但主期望值由公式直接计算。
- FP16/BF16，`M={0,1,8,33}`；K 覆盖 2560、3584、9728 与非 2 次幂小尺寸。
- residual None/存在、strided row residual。
- 全零、常量、正负极值、outlier、极小值、NaN/Inf 拒绝策略。
- scale、q、residual 分别检查；记录 max abs/rel error 与 q LSB 差异。
- CUDA graph capture/replay 不得分配 host 数据、同步或读取 GPU scalar。

### 9.3 验证命令

实施中按阶段运行：

```bash
# operator-local correctness
uv run python operators/attention/test.py
uv run python operators/fused_quant/test.py

# 现有生产路径门禁
uv run pytest tests/kernels/test_kernels.py \
  tests/kernels/test_paged_decode_int8.py \
  tests/kernels/test_paged_prefill_int8.py \
  tests/kernels/test_fused_activation_quant.py -q

# 受 import 迁移影响的模块集成
uv run pytest tests/engine/kv_cache tests/engine/test_mixed_prefill.py \
  tests/quantization/test_quant.py -q

# 静态与收口
uv run python -m compileall -q myvllm operators benchmarks
uv run pytest tests -q
uv run pytest --collect-only -q
git diff --check
```

实现前基线已执行目标 attention/fused-quant 测试：`32 passed, 14 warnings`。

## 10. Benchmark Plan

operator-local benchmark 只比较同一语义下的 PyTorch、Triton、native CUDA，以及可选
flash-attn 对照。correctness 与 benchmark 分进程/入口，不把首次 extension build 或
Triton autotune 算入稳态。

### Attention

- prefill：fresh varlen 与 paged prefix 分开；MHA/GQA；sequence 128–4096；page 16/64；
- decode：batch 1/2/4/8，context 2K/8K/16K；单核与 split-K；
- FP16 KV 三 backend；INT8 KV 保留项目要求的 FP16、完整反量化、融合 Triton三档；
- 报 median/P90、样本数、GPU/CUDA/Torch/Triton、shape、dtype、page size、warmup/repeat。

### Fused quant

- RMSNorm(+residual)+A8 与 `producer FP output + 独立 A8` 对照；
- SiLU-and-Mul+A8 与非融合链对照；
- `M={1,8,32,128,512}`，Qwen3-4B K={2560,9728}；
- 分别报告 Triton、CUDA 与非融合链，不用 kernel 推断端到端收益。

正式结果若需要落盘，复用 `benchmarks/protocol.py`；没有真实运行不得创建或更新
`results/`。

## 11. 任务清单与依赖

### T0：冻结基线与源代码边界

- **输入**：nano 当前测试基线、dirty 的 `mini-flash-attention` 工作区。
- **输出**：记录两个仓库 revision/dirty 文件；确认 `q_batch_stride` 等源不一致的处理；
  明确 CUTLASS 来源与许可状态。
- **依赖**：无。
- **验收**：不覆盖任何用户修改；能够从选定源树编译最小 CUDA attention smoke，或因许可/
  源不一致按停止条件报告。

### T1：建立 `operators/` 骨架与独立 oracle

- **输入**：本 spec 的目标树和 API 契约。
- **输出**：package/init、PyTorch baseline、operator-local test/benchmark 空入口、
  setuptools discovery。
- **依赖**：T0。
- **验收**：CPU import 不触发 CUDA build；oracle 自检通过；未知 backend 不会 fallback。

### T2：迁移 Triton attention

- **输入**：`triton_attn.py`、`triton_flash_decode.py`、`triton_prefill.py`、
  `paged_decode_int8.py`。
- **输出**：`operators/attention/triton/`；新旧 API 对拍测试。
- **依赖**：T1。
- **验收**：迁移阶段不改 kernel body/配置；现有 attention 与 INT8 paged 测试全部通过。

### T3：迁移 Triton fused quant

- **输入**：`triton_fused_quant.py` 与当前生产 opmath 契约。
- **输出**：`operators/fused_quant/triton/kernel.py`；新旧 API 对拍测试。
- **依赖**：T1。
- **验收**：现有 bit-exact 生产链测试和 CUDA graph replay 测试通过。

### T4：提取并适配 native CUDA attention

- **输入**：选定的 mini core、CUTLASS/CuTe headers。
- **输出**：`operators/attention/cuda/csrc/`、lazy wrapper、build.sh。
- **依赖**：T0、T1。
- **验收**：FP16/BF16、MHA/GQA、varlen、paged prefill/decode 与 PyTorch oracle 对拍；
  page 16 乱序块表正确；自定义 scale 生效；current stream 与 graph 测试通过。

### T5：实现 native CUDA fused quant

- **输入**：T1 oracle、T3 Triton 契约。
- **输出**：两个 CUDA kernel、binding、wrapper、边界测试。
- **依赖**：T1、T3。
- **验收**：所有量化边界、residual、FP16/BF16、非对齐 K 与 graph replay 通过；无 FP
  中间张量和 host sync。

### T6：切换生产 import 与测试接线

- **输入**：T2/T3 已通过的新 Triton package。
- **输出**：engine/layer/reference/benchmark/test import 迁移；旧模块薄 re-export 或删除。
- **依赖**：T2、T3。
- **验收**：目标旧 import 的 `rg` 清零；production path counter/直接断言证明实际执行
  `operators.*`；相关模块集成测试通过。

### T7：三 backend correctness 收口

- **输入**：T2–T6。
- **输出**：operator-local 三方测试、错误路径与能力矩阵文档化。
- **依赖**：T4、T5、T6。
- **验收**：PyTorch↔Triton、PyTorch↔CUDA 全矩阵通过；不支持 INT8 CUDA 明确报错而非
  fallback；无只检查 finite 的伪 correctness。

### T8：Benchmark 与文档收口

- **输入**：T7 稳定实现。
- **输出**：可复现 benchmark 入口；必要的 README/architecture/code-map 更新；真实运行
  后才生成结果。
- **依赖**：T7。
- **验收**：benchmark 排除 build/autotune；完整 manifest；全量 pytest、compileall、
  diff check 通过；对抗式 review 完成。

依赖主链：`T0 → T1 → {T2,T3,T4}；T3 → T5；{T2,T3} → T6；{T4,T5,T6} → T7 → T8`。

## 12. 风险与停止条件

| 风险 | 缓解 |
| --- | --- |
| root `operators` 与生产 package 双份实现漂移 | 并存只用于迁移；切换后旧模块不得保留 kernel body |
| CUDA mini 的 page-16 寻址错误被 finite 测试漏掉 | 乱序块表 + gather oracle + 15/16/17 边界 |
| CuTe/CUTLASS 编译把 CPU CI 变红 | CUDA extension 延迟加载；CPU import 不编译 |
| CUDA reduction 顺序导致 q/scale 与 Triton 非 bit-exact | 以独立公式和明确 LSB/误差门限裁决，不拿一个优化 backend 当另一个 oracle |
| fused quant K=9728 register spill | 第一版允许两遍输入；register-cache 作为后续独立优化 |
| import 迁移扩大到 scheduler/KV 生命周期 | 立即停止并回到 spec，不把目录迁移变成语义重构 |
| 上游 CUDA 源没有可确认许可证 | 允许本地研究，停止公开发布/复制承诺 |
| 外部 dirty 工作区被覆盖 | 只读提取；任何 reset/checkout/clean 都禁止 |

额外停止条件：同一 backend correctness 连续三轮失败；必须更改量化格式、KV layout、
CUDA graph capture 边界或 Config 公共语义；必须删除断言或引入 silent fallback 才能接通；
缺 CUTLASS/GPU/ABI 导致关键验证无法完成。

## 13. Alternatives

### 13.1 继续把实现留在 `myvllm/kernels/`

不采用。无法形成 cookbook 风格的 backend 对照，CUDA educational/operator 代码会继续与
engine glue 混在一起。

### 13.2 重命名整个 `myvllm/kernels` 为 `operators`

不采用。会无差别搬动 GEMM、KV store、W4A16/Marlin 等无关模块，扩大 import 与文档
爆炸半径，偏离用户只抽 attention 与融合量化的范围。

### 13.3 把 fused quant 塞进 `mini-flash-attention`

不采用。两者 API、数据流和依赖不同，仓库/包命名会失真。根 `operators/` 下并列 family
既保留统一展示面，又不混淆职责。

### 13.4 直接照抄 cookbook 的 C ABI `.so + ctypes`

不采用。host wrapper 的同步会破坏 current-stream、CUDA graph 与性能口径；目录结构可
参考，FFI 机制必须使用 PyTorch CUDA extension。

## 14. Rollback

每个任务独立提交并可回滚：

1. T1–T5 只新增 `operators/` 与 package metadata，回滚不会影响生产引擎；
2. T6 单独提交 import 切换，失败时恢复旧 import，新 package 可继续独立研究；
3. 旧模块只在 T6 验收后删除，删除与新实现不混在同一不可拆提交；
4. 不修改 checkpoint、量化 artifact 或持久化 KV 格式，无数据迁移回滚问题。

## 15. Unresolved Questions

1. `mini-flash-attention` 的上游许可与应保留的 attribution 尚未联网核实；公开发布前必须
   解决。
2. CUDA attention 是否在后续新增 `Config.attention_backend="mini_cuda"`，由 T7/T8 的
   correctness、graph 与性能证据决定，不在本轮目录迁移中预设。
3. 旧 `myvllm.kernels.*` import 是否对仓库外用户构成兼容承诺目前无证据；默认在全仓迁移
   后删除薄 wrapper，如用户要求发布兼容层再单独保留。

## 16. 实施记录（2026-08-12）

### 16.1 与本 spec 的偏差

1. **§8.2 的两阶段迁移合并成一次切换。** spec 设想"先复制、再切 import、最后删薄
   re-export"。实施时用 `git mv` 直接移动并同步改写全部 import：只存在一份 kernel
   body，"新旧两份副本互相对拍"没有证据价值，真正的判据是既有测试对迁移后的代码
   仍然通过。§14 的回滚粒度不受影响——`operators/` 的新增与 import 切换仍是可分开
   还原的改动。
2. **§9.3 记录的基线 `32 passed` 与实测不符。** 实施前实际运行
   `tests/kernels/test_{kernels,paged_decode_int8,paged_prefill_int8,fused_activation_quant}.py`
   得到 **82 passed, 14 warnings**；迁移后同一命令仍是 82 passed。
3. **CUDA backend 的 head_dim 收窄到 64 / 128。** 上游 `HEAD_DIM_SWITCH` 覆盖 32–256
   共 8 档，与 dtype / varlen / paged-tile 组合后模板实例化数量与编译时间成倍上升。
   §9.1 已把 nano 主线限定在 64/128，其余档位在 wrapper 处显式报错，不做近似。
4. **不暴露 sliding window。** 上游 `ForwardParams` 有 window_size 参数，但本项目生产
   路径不用，且未纳入 correctness 矩阵；暴露一个没有证据支撑的开关不如不暴露。
5. **`myvllm/kernels/__init__.py` 不再 re-export attention。** 避免同一算子留下两条
   import 路径（原先它 re-export 了 `triton_decode_attention` 等四个符号）。

### 16.2 迁移期发现并修复的正确性缺陷

迁入的 CUDA 核里查出三个上游既有缺陷，全部**输出 finite**，只查 finite 的测试无法发现；
其中两个在 nano-vLLM 真实路径上必然触发。归因、负向对照与复现命令见
`docs/findings/mfa-cuda-attention-correctness.md`：

1. paged tile 跨物理块（`page_block_size < 64` 时），相对误差 0.18–0.51；
2. causal 掩码按左上对齐，`seqlen_q != seqlen_k`（cached prefix）时误差 ~1.2；
3. decode 尾段 shared memory 复用缺 `__syncthreads()`，随 `num_splits` 显形，误差 ~0.1。

另外补齐了一处 backend 契约分歧：`context_len == 0` 时 Triton 输出全零，而 CUDA 非
split 路径直接返回、把未初始化显存当结果交出。现已统一为输出全零。

### 16.3 验证结果

| 验证 | 命令 | 结果 |
| --- | --- | --- |
| operator-local attention | `uv run python operators/attention/test.py` | 124 cases，0 failed / 0 errors / 0 skipped |
| operator-local fused quant | `uv run python operators/fused_quant/test.py` | 448 cases，0 failed / 0 errors / 0 skipped |
| 目标 kernel 门禁 | `uv run pytest tests/kernels/... -q` | 82 passed（与迁移前基线一致） |
| import 迁移集成 | `uv run pytest tests/engine/kv_cache tests/engine/test_mixed_prefill.py tests/quantization/test_quant.py -q` | 171 passed |
| 旧 import 清零 | `rg "myvllm\.kernels\.(triton_attn\|triton_flash_decode\|triton_prefill\|triton_fused_quant\|paged_decode_int8)"` | 0 命中 |

attention 的 CUDA backend 需要 CUTLASS：`CUTLASS_DIR=<path> uv run python operators/attention/test.py`。

### 16.4 §15 未决问题的当前状态

1. **`mini-flash-attention` 上游许可仍未核实。** 该仓库本地没有 LICENSE 文件，README
   指向 `https://github.com/w4096/mini-flash-attention`。本轮只做本地技术迁移，
   `operators/attention/cuda/csrc/bindings.cpp` 顶部已标注来源。**向公开仓库发布前必须
   先核实上游授权与 attribution 要求**，这一条尚未解除。CUTLASS 本身是 BSD-3-Clause，
   且作为外部构建依赖引用，未复制进本仓库。
2. `Config.attention_backend="mini_cuda"` 仍未新增，符合 §4 的非目标。CUDA backend 目前
   只进入 operator-local correctness 与 benchmark。
3. 旧 `myvllm.kernels.*` import 已全部删除，未保留兼容 wrapper（无仓库外兼容承诺的证据）。
