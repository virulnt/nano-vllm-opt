# 优化点:自研 Triton Attention 算子接入推理引擎

> 目标:把 `myvllm/kernels/` 下自研的 decode attention 算子(dense 版 +
> split-K Flash Decoding 版)接入 `myvllm` 推理引擎,替换 `flash_attn` 库,
> 并保留 `flash_attn` 作为可切换的对照后端。
> 参考实现:MinivLLM(`E:\projects\cuda\MinivLLM\src`)。

## 1. 现状

### 1.1 引擎当前的 attention 路径(`myvllm/layers/attention.py`)

| 阶段 | 当前实现 | 输入布局 |
|------|----------|----------|
| KV 写入 | 自研 Triton `store_kvcache_kernel`(slot 扁平寻址) | `slot_mapping` |
| Prefill | `flash_attn_varlen_func`(库) | varlen `(total_tokens, nh, hd)` + `cu_seqlens` |
| Decode | `flash_attn_with_kvcache`(库) | 分页 cache + `block_tables` + `context_lens` |

引擎的 KV cache 是**分页**的:`(num_blocks, block_size=256, num_kv_heads, head_dim)`,
每个 decode step 通过 `context.block_tables[batch, i]` 查物理块。
每层 forward 从 `myvllm/utils/context.py` 的全局 `Context` 拿本 step 的元信息
(`is_prefill / cu_seqlens / slot_mapping / context_lens / block_tables`)。

### 1.2 自研算子现状(`myvllm/kernels/`)

| 文件 | 算子 | KV 布局 | 限制 |
|------|------|---------|------|
| `triton_attn.py` | `triton_decode_attention` | **dense** `(b, seq, nkv, hd)` | q_len=1, hd=128, fp16 |
| `triton_flash_decode.py` | `flash_decode_triton`(split-K) | **dense** 同上 | 同上 |
| `attention.py` | `paged_decode_attention` | 分页,但后端是 flash_attn 库 | 依赖旧版 transformers,仅用于 HF 模型 patch 实验 |

数值正确性已通过测试(vs PyTorch 参考实现,fp16 max_diff < 1e-3,
覆盖 GQA / 非对齐长度 / 空 split / 非连续 stride)。

**核心矛盾:自研 kernel 读的是 dense KV,引擎给的是分页 KV。**
这是集成要解决的第一个问题。

## 2. 参考:MinivLLM 的接线方式

MinivLLM(`src/myvllm/layers/attention.py`)完全不依赖 flash_attn 库,
结构值得直接照搬:

```
Attention.forward(q, k, v)
  ├─ store_kvcache(k, v, ...)                    # 每层先写入分页 cache
  ├─ if context.is_prefill:
  │     flash_attention_prefill(q, k, v, cu_seqlens, ...)   # 自研 varlen Triton
  └─ else:
        paged_attention_decode(q, k_cache, v_cache,
                               block_tables, context_lens, ...)  # 自研分页 Triton
```

要点:
1. **kernel 直接感知 block table**:decode kernel 内部做
   `token_idx → (block_tables[b, token//block_size], token%block_size)` 的地址翻译,
   不需要把 cache gather 成 dense——这才是 PagedAttention 的意义。
2. **分发逻辑全部收在 `Attention.forward`**,靠全局 context 驱动,
   模型代码(qwen3.py / llama.py)零改动。
3. 它的 decode kernel 用了逐 token 标量循环查 block table,效率差
   (每个 token 一次 `tl.load`)。我们的实现要避开这一点,见 3.1。

## 3. 集成方案

### 3.1 第一步:decode kernel 分页化(核心工作)

给 `_decode_attn_kernel` / `_flash_decode_split_kernel` 增加分页寻址模式,
新增参数:`BlockTable_ptr`、`ContextLens_ptr`、`BLOCK_SIZE: tl.constexpr`。

改动点只在 **K/V block 的地址计算**,online softmax 主体不变:

```python
# dense 版(现状):
k_ptrs = k_base + block_range[:, None] * stride_kn + d_range[None, :] * stride_kd

# 分页版:
#   利用 BLOCK_N(64) 整除 kvcache_block_size(256):
#   一个 KV tile 落在同一个物理块内,每个 tile 只需查一次 block table(标量 load)
logical_block = block_start // BLOCK_SIZE                       # 标量
phys_block    = tl.load(BlockTable_ptr + batch_idx * max_blocks + logical_block)
in_block_off  = block_range % BLOCK_SIZE                        # (BLOCK_N,)
k_ptrs = (K_cache_ptr
          + phys_block * BLOCK_SIZE * stride_kn                 # 物理块基址
          + in_block_off[:, None] * stride_kn
          + kv_head_idx * stride_kh + d_range[None, :] * stride_kd)
```

配合两处小改:
- `seq_len` 从标量改为 `tl.load(ContextLens_ptr + batch_idx)`(每序列长度不同);
- mask 用 `block_range < context_len`。

这样每个 tile 只有一次标量 block table 查找,K/V 加载仍是合并访存,
避开 MinivLLM 逐 token 查表的性能坑。

约束检查:`kvcache_block_size=256`,`BLOCK_N=64`,256 % 64 == 0 成立;
在 wrapper 里 `assert block_size % BLOCK_N == 0` 兜底。

### 3.2 第二步:接入 `layers/attention.py`,加后端开关

`Config` 增加一个字段(或环境变量,便于 benchmark 脚本切换):

```python
# config.py
attention_backend: str = "flash_attn"   # "flash_attn" | "triton"
```

`Attention.forward` 的 decode 分支改为分发:

```python
else:  # decode
    if self.backend == "triton":
        o = paged_decode_triton(          # 3.1 的分页版 kernel
            q, k_cache, v_cache,
            context.block_tables, context.context_lens,
            scale=self.scale, block_size=self.block_size)
    else:
        o = flash_attn_with_kvcache(...)  # 现状,保底路径
```

注意 backend 参数要从 `Config` 一路传到 `Attention.__init__`
(经 `model_runner → model → decoder layer`),或者放进全局 context。
建议走 `Config`,和 `kvcache_block_size` 的传递方式保持一致。

另一个衔接点:引擎 decode 时 q 形状是 `(batch, num_heads, head_dim)`,
flash_attn 路径靠 `q.unsqueeze(1)` 变 `(b, 1, nh, hd)`;自研 wrapper
对齐同一约定即可,内部 stride 传参已经与布局解耦。

### 3.3 第三步:prefill 路径(可选,第二阶段)

自研算子目前没有覆盖 prefill。两个选择:
- **A(推荐先做)**:prefill 继续用 `flash_attn_varlen_func`,只替换 decode。
  decode 占生成阶段绝大部分时间,是收益主体;先集成、先测。
- **B**:移植 MinivLLM 的 `flash_attention_varlen_kernel`(varlen Triton prefill,
  在其 `layers/attention.py`,online softmax 结构与我们的 split kernel 同源),
  作为 `triton` 后端的 prefill 路径。
  注意它不支持 prefix cache(prefill 时 `block_tables is not None` 的分支),
  该情况必须回退 flash_attn。

### 3.4 第四步:长序列用 split-K 版本

decode 分发时按序列长度选 kernel(阈值待 benchmark 校准):

```python
if context_lens_max >= SPLIT_THRESHOLD:      # 如 1024,由 model_runner 预计算
    o = paged_flash_decode_triton(...)       # split-K 分页版
else:
    o = paged_decode_triton(...)             # 单 kernel 分页版
```

split-K 的收益场景是 **batch × num_q_heads 小而 seq_len 长**(SM 吃不满);
大 batch 时单 kernel 版反而省一次归约。`auto_num_splits` 已实现该权衡,
只需把 `sm_count` 改为 `torch.cuda.get_device_properties(0).multi_processor_count`
(启动时查一次缓存住)。

## 4. 需要同步处理的限制

| 限制 | 现状 | 处理 |
|------|------|------|
| `head_dim == 128` 硬编码 | Qwen2.5-7B / Llama-3.2-3B 是 128,但 Llama-3.2-1B、Qwen2.5-0.5B 是 64 | `HEAD_DIM` 本就是 constexpr,wrapper 断言改成"2 的幂"并透传即可 |
| 仅 fp16(写回 `to(tl.float16)`) | 模型权重多为 bf16 | 写回改 `out_vec.to(Out_ptr.dtype.element_ty)`,断言放宽到 fp16/bf16 |
| q_len == 1 | decode 恒成立 | 不处理;prefill 走另一条路径 |
| prefix cache prefill | 自研 kernel 不支持 | `is_prefill and block_tables is not None` 时强制回退 flash_attn |
| `kernels/attention.py` 的 HF patch | 依赖 transformers ≤4.37 旧 API,当前环境 5.12.1 跑不了 | 与引擎集成无关,是独立的 HF 实验代码,不阻塞本方案 |

## 5. 验证与验收

1. **单元测试**(建议固化到 `tests/test_kernels.py`):
   分页版 kernel vs `flash_attn_with_kvcache`,覆盖
   不等长 batch、context_len 跨块边界(255/256/257)、GQA、块表乱序(非恒等映射)。
2. **端到端一致性**:`example.py` 分别用两个 backend 跑同一 prompt,
   greedy 采样下对比前 N 个 token(fp16 舍入导致的偶发分叉属正常)。
3. **性能**:`bench.py` 对比两 backend 的 decode TPS;
   再按 seq_len ∈ {256, 1K, 4K, 16K} 扫 decode 延迟,校准 3.4 的 SPLIT_THRESHOLD。
   预期:自研 Triton 版达到 flash_attn 的 70%~90%(带宽瓶颈,差距主要来自
   flash_attn 的 cp.async 流水线),split-K 版在长序列小 batch 场景反超单 kernel 版。

## 6. Benchmark 结果（2026-07-02 实测）

脚本:`benchmarks/benchmark_decoding.py`(kernel 级)、`benchmarks/benchmark_tps.py`(端到端,`--backend` 切换)。

### 6.1 Kernel 级(Qwen3-0.6B 形状:nq=16, nkv=8, hd=128, fp16, block=256)

| batch | seq | flash_attn | paged | split-K | paged/fa | splitK/fa |
|------:|----:|-----------:|------:|--------:|---------:|----------:|
| 1 | 1024 | 0.026ms | 0.038ms | 0.259ms | 0.67x | 0.10x |
| 1 | 4096 | 0.059ms | 0.141ms | 0.175ms | 0.42x | 0.34x |
| 1 | 16384 | 0.154ms | 0.875ms | 0.325ms | 0.18x | 0.47x |
| 4 | 4096 | 0.154ms | 0.262ms | 0.305ms | 0.59x | 0.51x |
| 16 | 1024 | 0.161ms | 0.148ms | 0.231ms | **1.09x** | 0.70x |
| 16 | 4096 | 0.606ms | 0.579ms | 0.609ms | **1.05x** | 1.00x |
| 64 | 2048 | 1.146ms | 1.199ms | 1.239ms | 0.96x | 0.93x |
| 256 | 512 | 1.164ms | 1.923ms | 1.917ms | 0.61x | 0.61x |

结论:
- **中等 batch(16~64)即到达带宽瓶颈(~460GB/s),paged 版与 flash_attn 打平或略胜**——符合第 5 节预期。
- **小 batch × 长序列是 paged 版的最差区间**(1×16K 仅 0.18x,SM 吃不满);split-K 有效(0.18x→0.47x),
  是 SPLIT_THRESHOLD 的目标区间,但 `auto_num_splits` 在此偏保守(只给 4 splits),可再调。
- **大 batch(256)时 0.61x 的差距来自 GQA 流量翻倍**:当前 kernel 每个 q head 独立读一遍 KV
  (nq/nkv=2 → KV 读 2 次),flash_attn 按 GQA group 组织、KV 只读一次。
  下一步优化:一个 program 处理同一 kv_head 下的整组 q heads。

### 6.2 端到端 TPS(Qwen3-0.6B,128 seqs,in≤512/out≤512,CUDA graph)

| backend | Throughput |
|---------|-----------:|
| flash_attn | 4075 tok/s |
| **triton(自研)** | **4620 tok/s(+13%)** |

真实负载(混合长度、中等 batch)恰好落在 paged 版的优势区间,整机吞吐反超 flash_attn。

## 7. 实施顺序小结

```
[1] decode kernel 分页化(triton_attn.py 加 paged 变体)      ← 核心
[2] 单测:vs flash_attn_with_kvcache                          ← 正确性门槛
[3] Config.attention_backend + Attention.forward 分发          ← 接线
[4] 端到端一致性 + bench.py TPS 对比                           ← 验收
[5] split-K 分页化 + 长度阈值分发                              ← 性能进阶
[6] (可选) 移植 varlen prefill kernel,替换 flash_attn 全家    ← 第二阶段
```
