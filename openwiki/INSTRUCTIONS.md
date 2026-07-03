本仓库（nano-vllm-opt）是基于 nano-vLLM 的推理优化项目，目标是在单张 RTX 4070 SUPER（12 GB）上为 Qwen3-4B 打通 W8A8 量化 + INT8 分页 KV Cache + 融合 Triton 注意力 + 缓存管理与评测的完整链路。生成文档时请重点覆盖：

1. 架构总览
   - `myvllm/engine/`：调度器、block manager、KV backend/layout、驱逐策略、PD 分离、投机解码
   - `operators/`：全部算子（attention、producer-fused quantization、per-token 量化、INT8 GEMM、W4A16、KV cache store/dequant）
   - `myvllm/quant/`：compressed-tensors 加载、量化格式 dispatch、RTN/SmoothQuant（仅作 oracle，不是生产路径）
   - `myvllm/layers/`：linear、attention、量化层、sampler 等模型组件

2. 关键不变式（务必如实反映，不要弱化或省略）
   - 真实 W8A8 引擎路径只吃 compressed-tensors 产物；nano-native 量化实现（rtn.py、smoothquant.py）仅做数学对拍，不是生产血缘
   - INT8 KV 是在线 per-token-per-KV-head symmetric、scale-only：signed int8 payload 与单个 FP32 缩放因子按同层同物理块索引绑定，没有零点，生命周期与物理块一致；缩放因子取 FP32 是硬要求，该布局与退役的非对称 uint8 契约逐字节等大，不得对外叙述成显存收益
   - `kvcache_block_size` 默认 16，合法值必须是 2 的幂且 >= 16，这是 Triton tile 对齐的硬约束，不是可自由调节的调度参数
   - 项目不允许 silent fallback：目标 kernel/量化格式/执行路径不可用时必须显式报错或由 Config 字段明确选择
   - 不要把 nano-vLLM 原有的前缀哈希、引用计数、空闲队列表述为本项目原创
   - W4A16 只有项目内 Triton 实现（`operators/w4a16/triton/`，`myvllm/layers/linear.py` 硬导入并断言 tp=1）；Marlin 已整体删除，`pyproject.toml` 也没有 `marlin` extra，`Config` 中不存在 `w4a16_backend` 字段
   - `results/system/speculative/report.md` 中「Stage B 未启动」是 EAGLE-3 接入调度器之前的历史门禁结论，只证明当时的 top-1 探针与 AngelSlim 对齐修正，不包含当前引擎性能；重新生成投机解码相关页面时不得把这句历史结论当作当前状态引用，也不得因此把 EAGLE-3 写回「未接入」口径
   - `attention_backend="cuda"` 下的 scale-only INT8 与 FP8 分页 KV 已覆盖写入、prefix/chunked paged prefill 与 decode 三条路径；量化 paged prefill 直接读取 payload、FP32 scale 页和 block table，不物化 dense KV，也不回落 Triton。它们均为 correctness-first 实现，只有算子/引擎 correctness 与 standalone kernel CUDA graph capture/replay 证据，不能写成性能收益或端到端结论
   - 投机解码：`speculative_method` 支持 `"ngram"` 与 `"eagle3"`；EAGLE-3 已从 worker 侧（`Eagle3Proposer`、`ModelRunner.run_speculative()`）接入调度器槽位预留，不再是仅有 Stage A 探针、调度器抛 `NotImplementedError` 的旧口径。硬约束：`tensor_parallel_size==1`；draft 状态必须在 finish/abort/preempt 时经 `dead_seq_ids` 显式 release，不能依赖 GC；前缀缓存命中序列显式禁用投机（不使用缺失的融合特征）；`temperature==0` 时投机与非投机逐 token 输出必须严格一致。当前只有生命周期与正确性证据，接受长度、TTFT/TPOT、吞吐与 W8A8/INT8 KV 组合的端到端收益仍无 `results/` 支撑，不得外推为性能结论

3. 事实源优先级（写文档时按此裁决冲突）
   用户当前任务要求 > 已确认 feature spec（.superpowers/specs/，本地保留、未公开） > results/ 下的实测证据 > 当前代码/测试/配置 > README 与本 wiki 等说明文档

4. 需要跳过/降权的内容
   - `data/`、`logs/`、`.codegraph/` 视为生成物或索引缓存，不需要当作文档来源
   - `.superpowers/plans/` 是历史计划，不代表当前状态
   - `docs/architecture.md` 与 `docs/project-design-report.md` 已从仓库移除，不要再引用或按它们的口径裁决冲突；原本由它们承担的项目范围与架构导航，现在由本 wiki 的 `quickstart.md` 和 `architecture/overview.md` 承担
   - 未实测的性能或精度数字一律不得写成已验证结论，没有 results/ 佐证时写明“未覆盖”

5. 写作要求
   - 中文为主，不夹杂散落英文；术语统一译成中文，只保留代码符号、量化记号（如 W8A8、INT8）、专有名词
   - 涉及 tensor shape/dtype/layout/生命周期的描述必须和代码一致，不要臆测或外推未实测的性能数字

6. OpenWiki 信息架构约束
   - 顶层只出现 `operators/` 与 `profiling/`，不再保留 `kernels/` 与 `operations/`
   - `operators/` 作为算子 subsystem 主入口，必须区分 operator abstraction、backend 与具体 CUDA/Triton kernel implementation
   - `profiling/` 必须按 operator → engine → end-to-end 三层组织性能分析，明确 TTFT / TPOT / throughput / peak memory 的适用层级
   - microbenchmark 不得直接外推为 end-to-end 收益；performance claim 必须关联 `results/` 实测

7. Operators 栏目生成意图
   - 以 `operators/overview.md` 为算子 subsystem 主入口
   - 明确 PyTorch / Triton / CUDA backend 是平级的显式选择，禁止自动 dispatch 或 silent fallback
   - 区分 production path（Triton 与显式 `attention_backend="cuda"`）和 oracle/reference path（PyTorch）；CUDA 的量化 paged prefill/FP8 路径只能标为 correctness-first，不能外推性能
   - attention、quantization、GEMM、W4A16、KV cache store/dequant 作为并列算子族
   - 必须说明 operator contract：dtype、shape、layout、failure semantics

8. Profiling 栏目生成意图
   - 以 `profiling/benchmarks.md` 描述 Performance Profiling 方法论
   - 以 `profiling/evaluation.md` 描述 performance optimization 的 quality gate（PPL / logits fidelity / recovery / adapter parity）
   - 必须建立 operator → engine → end-to-end 的测量层级
   - operator 层关注 kernel latency、memory bandwidth、occupancy / launch overhead
   - engine 层关注 batch composition、KV capacity、scheduler behavior、cache hit / eviction
   - end-to-end 层关注 TTFT、TPOT / ITL、throughput、peak GPU memory
   - 任何 performance claim 必须说明归因路径：operator benchmark → engine attribution → end-to-end confirmation
