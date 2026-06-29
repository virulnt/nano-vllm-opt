我建议不要从“再做一个优化点”开始，而是反过来设计一个 **performance narrative benchmark**。

目标不是证明：

> 我的 kernel 快。

而是证明：

> 我解决了 4070 SUPER 12GB 上 Qwen3-4B serving 的核心瓶颈：KV memory pressure，然后通过 kernel + cache + scheduler 联动提升吞吐。

---

## 总体路线

我建议做一个 **Baseline → Diagnosis → Optimization → Attribution** 四阶段。

```text
                Qwen3-4B
                   |
             nano-vLLM baseline
                   |
        -------------------------
        |                       |
    measure                 profile
        |                       |
  KV bottleneck?          kernel bottleneck?
        |
        v

     Optimization stack

 W8A8
  +
 INT8 KV
  +
 Prefix Cache
  +
 Paged Eviction

        |
        v

  End-to-end benchmark
```

---

# Phase 1：建立 baseline

先不要优化。

固定：

```
GPU:
RTX 4070 SUPER 12GB

Model:
Qwen3-4B BF16

Runtime:
nano-vLLM original

Dataset:
ShareGPT / synthetic workload

Metrics:
```

必须测：

## 1. Memory

### Model

```
model weights:
xx GB
```

### KV

关键：

```
KV bytes/token

=
2(K,V)
× layers
× kv_heads
× head_dim
× dtype_bytes
```

然后：

```
max KV tokens
max sequences
```

例如：

```
BF16 KV:

GPU free memory:
8GB

KV/token:
1.2MB

capacity:
~6800 tokens
```

---

## 2. Serving metrics

不要只测 latency。

至少：

| 指标               | 意义            |
| ------------------ | --------------- |
| TTFT               | prefill latency |
| TPOT/ITL           | decode latency  |
| tokens/s           | 吞吐            |
| max concurrent seq | 容量            |
| OOM boundary       | 极限            |

---

设计 workload：

### Case A：single user

看 latency

```
prompt 512
generate 256
```

---

### Case B：多用户

重点。

例如：

```
concurrency:

1
4
8
16
32
```

观察：

```
throughput vs concurrency
```

通常 baseline 会：

```
1
4
8
16
↓
OOM
```

---

# Phase 2：找到瓶颈

这里非常重要。

不要直接说：

> INT8 KV 提速

要证明：

为什么。

---

## 实验 1：KV memory scaling

跑：

```
BF16 KV
INT8 KV
```

看：

```
max concurrency
```

例如：

baseline:

```
BF16 KV

8 concurrent
OOM
```

优化:

```
INT8 KV

16 concurrent
OK
```

这个故事很强。

因为：

不是 kernel 快。

而是：

```
KV bytes ↓

memory capacity ↑

scheduler batch ↑

GPU utilization ↑

throughput ↑
```

---

# Phase 3：加入优化逐层 attribution

不要一次打开全部优化。

应该：

## Version 0

baseline

```
BF16
no prefix cache
```

---

## Version 1

INT8 KV

只改：

```
KV storage dtype
```

测：

```
memory
capacity
throughput
accuracy
```

得到：

```
INT8 KV:

memory -50%

throughput +xx%
```

---

## Version 2

加入 prefix cache

测试：

固定：

```
shared prefix
+
different suffix
```

例如：

```
system prompt:
2k tokens

users:
100 requests
```

测：

```
prefix hit rate

prefill tokens saved

TTFT
```

故事：

```
prefix cache hit

↓

avoid duplicate prefill

↓

TTFT ↓
```

---

## Version 3

加入 eviction

构造压力：

```
continuous arrival

long context

limited KV memory
```

比较：

baseline:

```
OOM
```

optimized:

```
evict low-value pages
continue serving
```

这个特别适合面试。

因为它体现：

```
memory management
+
scheduler
```

---

# Phase 4：kernel optimization 单独讲

这里不要混到 serving 主结果。

单独：

## W8A8

测：

```
FP16 GEMM

vs

INT8 GEMM
```

指标：

```
kernel latency
TFLOPS
memory bandwidth
```

然后映射：

```
kernel speedup

↓

layer latency

↓

decode token latency
```

---

# 最终 presentation 应该长这样

## Baseline

```
Qwen3-4B BF16

RTX4070S 12GB

max concurrency: 8
throughput: 35 tok/s
TTFT: 800ms
```

---

## Optimization

```
INT8 KV
+
W8A8
+
Prefix Cache
+
Paged Eviction
```

结果：

```
max concurrency: 20

throughput: 80 tok/s

TTFT:
800ms -> 300ms (prefix hit workload)

OOM:
8 seq -> 20 seq
```

---

然后解释：

### 为什么吞吐提升？

不是：

```
INT8 faster
```

而是：

```
INT8 KV
    |
    v
KV memory/token ↓50%

    |
    v

more active sequences

    |
    v

continuous batching size ↑

    |
    v

GPU utilization ↑

    |
    v

throughput ↑
```

同时：

```
W8A8

↓

decode GEMM latency ↓
```

抵消：

```
quant/dequant overhead
```

最终：

```
system throughput ↑
```

---

# 我认为你的项目最应该补的不是更多算法，而是这三个东西

## 优先级 1（最高）

### 完整 serving benchmark harness

类似：

```
bench_serving.py

output:

json

{
 model,
 gpu,
 concurrency,
 ttft,
 tpot,
 throughput,
 kv_usage
}
```

这是项目从“kernel playground”到“runtime project”的关键。


---

## 优先级 2

### 做一个 KV cache dashboard

输出：

```
before:

KV memory:
8GB

capacity:
12k tokens


after:

KV memory:
4GB

capacity:
24k tokens
```

非常直观。


---

## 优先级 3

### 做一次 Nsight Systems + Nsight Compute 分析

证明：

baseline:

```
memory bound
```

优化后：

```
GEMM utilization ↑
idle gap ↓
batch ↑
```

---

我不建议现在继续加：

- MoE
- EAGLE
- 更多 speculative decoding
- 更多 API feature

这些会让项目变宽。

你现在最缺的是把已有的：

```
quantization
+
KV cache
+
kernel
+
scheduler
```

串成一个完整 inference system story。

这个方向和你声呐 CUDA 项目的方法论其实一致：**先建立瓶颈证据，再做针对性优化，再解释收益来源。**