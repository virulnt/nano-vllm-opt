# nano-vllm-opt · Claude 开发指南

## 1. 定位与事实源

基于 nano-vLLM，在 RTX 4070 SUPER 12 GB 单卡上优化 Qwen3.5-4B text-only 推理，三条主线与
README 一致：

- **量化与解码优化**：compressed-tensors FP8 W8A8 权重、运行时 FP8 KV；GDN 解码 CUDA 核心
  （原地更新递归状态、融合门控归一化）与激活量化融合；
- **混合前缀缓存**：KV 前缀块 + GPU/CPU 两级 GDN 状态快照（淘汰默认 LRU，ARC 显式可选）；
- **请求抢占与恢复**：KV 与 GDN 状态作为同一快照异步换出 / 换回（`hybrid_swap`）。

文档中的「状态快照」对应代码里的 checkpoint。Qwen3 / Llama、INT8 W8A8、INT8 KV、KV 驱逐、
MTP 投机解码（`speculative_method='mtp'`）是保留能力，仍受同一套不变式与测试约束，但不是 README 主线。

冲突时按此顺序裁决：用户当前任务 → 当前代码、测试与 `Config` → README「性能」与
`docs/benchmark-details.md`（来自冻结批次）→ 本地 `benchmark/results/optimization-report.md`
→ `openwiki/` 与外部文档。历史计划（本地 `.superpowers/plans/`）是设计记录，不替代当前实现；
报告与 README 的数字只代表其声明的硬件、版本与 workload，不外推为当前性能。`openwiki/` 是 OpenWiki 生成的只读资料，不手改。

## 2. 核心不变式

- 真实引擎只接受 compressed-tensors 产物：`w8a8_int8`（int-quantized）与 `w8a8_fp8`
  （float-quantized）。`myvllm/quant/` 的 RTN / SmoothQuant 只作数学 oracle 与对拍。
- INT8/FP8 KV 采用在线 per-token-per-KV-head、scale-only 存储：payload 为
  `torch.int8` / `torch.float8_e4m3fn`，每个 payload 对应一个 FP32 scale，无零点；
  payload 与 scale 的分配、共享、复用和回收生命周期一致。
- 新鲜 prefill 使用原精度 KV；8-bit 回读只覆盖 decode、prefix hit 与 chunked prefill。
- Qwen3.5 的 GDN 活动递归状态默认 INT8（`hybrid_state_active_dtype`），与 INT8 状态快照同一字段表与
  量化公式（每（层，头，v）列沿 K 取 absmax、KVInt8Policy）：decode core 每步反量化 → 更新 → 重新量化，
  prefill 路径在进出 FLA 时反量化 / 量化；快照、host 层与 swap 同格式时逐字段拷贝、逐位一致。
- `kvcache_block_size` 默认 16，必须为不小于 16 的 2 次幂。Qwen3.5 的能力矩阵再把
  KV dtype、attention backend 与 block size 绑成一组：原精度 KV 配 `flash_attn` 且 block 为
  256 的倍数，FP8 KV 配 `cuda`（默认）或 `triton`（两者都覆盖 head_dim=256）且 block 16。
  量化 KV + `cuda` 的 prefill 默认（`quantized_prefill_backend='auto'`）走 flash-attn：分页 prefill
  先把 8-bit 页反量化成 256-token 临时页，KV 写入、decode 与 cache 布局不变；未装 flash-attn 等
  前提不满足时 auto 解析为 `native`，显式 `flash_attn` 则报错。
  CPU checkpoint 层与 `hybrid_swap` 可与 CUDA graph 共存：异步传输必须排在 graph capture 之外
  （offload/swap 入口断言），
  restore 的消费者经 compute-stream event dependency 保证可见性；capture 交给 FLA 的
  `cu_seqlens_q` 必须由 graph manager 持有至 graph 销毁，不能随 `reset_context()` 释放。
- MTP 投机解码（`speculative_method='mtp'`，仅 Qwen3.5 text-only）：`mtp_model` 指向
  `python -m myvllm.quant.mtp_artifact` 从 BF16 base 抽出的 `mtp.*`（自量化产物不含它），要求
  `kvcache_dtype='fp8_per_token_head'` 与 `gdn_decode_core_backend='cuda'`，不满足即报错。
  每条序列持有 1+k 个 GDN 槽（`HybridStatePool`）：验证步用逐位置 kernel 把第 t 个 token 之后的
  状态写进第 t 个槽（FP32 与 INT8 活动态都支持，INT8 时每个位置各自量化并写 scale，下一个 token
  从量化后再反量化的值起步），接受 n 个后只改槽索引、不拷贝。逐位置 kernel 与逐 token 单次调用
  逐位一致；但验证行走 paged prefill，整条贪心输出与非投机只保证到近似平局（分叉点 top-2
  logit 差很小），不保证逐 token 相同。`enforce_eager=False` 只捕获纯验证批的 CUDA graph
  （`engine/spec_graph.py`）。draft 出的 token 在提交前不进前缀哈希、不发布检查点。
  验证支持温度与 top-p / top-k / min-p / presence penalty（penalty 历史按位置只计入 `drafts[:i]`）；
  可选 `mtp_draft_vocab`（`python -m myvllm.quant.mtp_draft_vocab` 产出）让 draft 只在高频词子集上
  算 lm_head，验证仍用整词表，只影响接受率。
- 不允许 silent fallback：目标 kernel、量化格式或执行路径不可用时必须显式报错，
  或由 `Config` 字段明确选择。

`Config` 字段定义在 `myvllm/config.py`，校验与断言在 `myvllm/preflight.py`；两者是执行路径
的事实源。新增开关必须在这里同步定义和校验。

## 3. 仓库地图

| 路径 | 职责 |
| --- | --- |
| `main.py` | Qwen3.5-4B 单卡 CLI 入口 |
| `myvllm/config.py`、`myvllm/preflight.py` | `Config` 字段与执行路径校验 |
| `myvllm/engine/` | 调度、单卡 worker、runtime_memory / runtime_client、MTP 投机（`speculative.py`、`spec_graph.py`）、`kv/`（block manager、backend/layout/quant、前缀缓存（LRU 默认 / ARC 可选）、驱逐）、`hybrid/`（state / prefix / offload / swap / transfer） |
| `myvllm/layers/`、`myvllm/models/` | 模型组件与 Qwen3 / Qwen3.5 / Llama 定义，Qwen3.5 MTP draft 层（`qwen3_5_mtp.py`） |
| `myvllm/quant/` | compressed-tensors 加载、dispatch、RTN / SmoothQuant oracle，MTP 权重抽取（`mtp_artifact.py`） |
| `operators/` | 算子族 `attention`（含 `preprocess` 融合与 `decode_tuning`）、`kv`、`kv_scoring`（可选驱逐分数，默认不启用）、`quant`、`gemm/{int8,fp8}`、`recurrent/gdn`；每族含 cuda / cutlass / triton / pytorch oracle，只放数学语义、layout 契约与 kernel；`common/` 放 CUDA extension JIT 加载器、共用归约 / activation 量化头与 Triton 数值原语（`triton_ops.py`）；backend 选择、运行时状态与生命周期在 `myvllm/` |
| `benchmark/` | README 表的两步入口 `experiments.py`、4B 完整配置 `readme-4b.json`、9B 待标定模板 `readme-9b.json`，以及编排与汇总模块 |
| `docs/` | 架构图（`*.excalidraw`）与 README 实测明细（`benchmark-details.md`） |
| `openwiki/` | 生成的只读资料 |
| `third_party/cutlass` | git submodule |

**本地保留、不入库**：`tests/`（全部单元 / 边界 / 回归测试与 benchmark harness，`benchmark/`
依赖它）、`benchmark/results/optimization-report.md`、`data/`、`logs/`、`.superpowers/`、`.pi/`、`AGENTS.md`。
改这些文件不会出现在 `jj status` 里，但本地照常生效；`.claude/settings.local.json` 由
`.git/info/exclude` 忽略。

## 4. 环境与验证

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators benchmark
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

README 表格流程见 README「复现性能数据」：`pilot` 跑完整矩阵，`render` 只读落盘结果，不加载模型。
`tests/conftest.py` 强制 `TORCH_COMPILE_DISABLE=1`；其 eager 舍入不等于生产路径。

## 5. 任务分级

| 级别 | 适用 | 流程 |
| --- | --- | --- |
| S | 注释、文档、局部 bug、低风险配置 | 读目标与测试 → 最小改动 → 最小验证 |
| M | 单模块功能或跨 2–4 文件改动 | 扫调用链 → 简短计划与验收条件 → 实现与验证 |
| L | KV 布局、scheduler/sequence、CUDA graph、量化格式、checkpoint / swap 生命周期、公共接口或有明确依赖链的大改动 | 已有 `.superpowers/plans/` 就直接续做；否则先写契约（目标与非目标、不变式、调用链与生命周期、独立 oracle 与验证命令），再自底向上小步实现、逐步验证 |

## 6. 默认工作流

先确认入口、调用链、shape/dtype/device、生命周期约束和相关测试；沿用既有抽象，
不删断言、异常检查或数据完整性保护来换便利。按静态/导入、目标测试、子系统测试、
端到端路径的风险顺序验证。完成后按 `.claude/agents/deep-reviewer.md` 反向自审。
外部资料先搜本地代码；官方 API 用 context7，论文与上游实现用 exa / github，记下 URL 与版本。

## 7. 停止条件

需求与当前不变式冲突、需要改变公共格式或 `Config` 语义、连续三次验证失败、或范围扩展到
未计划的 scheduler / CUDA graph / block table / 兼容性改造时，先报告而不是继续扩大改动。

## 8. 汇报

汇报“做了什么 → 改了哪里 → 实际验证命令与结果 → 未验证与风险”。不得声称运行过未执行的
命令；性能、质量和兼容性结论必须有实测证据。

## 9. 规则索引

| 文件 | 何时读 |
| --- | --- |
| `rules/comments.md` | 写 Python / C++ / CUDA 代码前 |
| `rules/kernels.md` | 改 Triton / CUDA kernel、量化层或数值测试 |
| `rules/kv-cache.md` | 改 KV 布局、block manager、驱逐、hybrid state / swap、scheduler / sequence |
| `rules/quantization.md` | 改量化产物、加载或 dispatch |
| `rules/benchmarks.md` | 改 `benchmark/` 或 `tests/benchmarks/`，或给出任何性能数字 |
| `rules/tests.md` | 改 `tests/**` |
| `rules/version-control.md` | 任何 VCS 操作前 |

带 `paths:` 的规则在读写匹配文件时自动注入，`version-control.md` 常驻加载。pi / Codex 从
`AGENTS.md` 进入，按它显式读取规则；共同事实源是本文件。

<!-- OPENWIKI:START -->

## OpenWiki

See [AGENTS.md](AGENTS.md) for OpenWiki agent instructions.

<!-- OPENWIKI:END -->
