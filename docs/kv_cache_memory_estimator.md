# KV cache 显存估算与推理内存模型

## 1. 为什么需要 KV cache

自回归 decode 每一步只产生一个新 token，但新 token 仍要关注此前所有 token。如果每步重新计算全部历史 token 的 Key/Value，计算量会不断重复。KV cache 保存每一层历史 token 的 K 和 V，使后续步骤只计算新 token 的投影，再与缓存做 attention。

因此：

- prefill 一次处理整个 prompt，计算密集、并行度高，主要决定 TTFT；
- decode 每步只处理一个新 token，却要读完整 KV cache，通常更受显存带宽与调度开销影响，主要决定 ITL/TPOT。

## 2. 基本公式

对 decoder-only Transformer：

```text
KV bytes
= 2                       # K 与 V
× num_layers
× resident_tokens         # 所有同时驻留序列的 prompt + 已生成 token
× num_kv_heads
× head_dim
× dtype_bytes
```

其中 `resident_tokens` 可写成 `batch × average_sequence_length`。GQA/MQA 必须使用 `num_key_value_heads`，不能误用 query attention heads；这正是它们减少 KV cache 的原因。

理想情况下，tensor parallel 会把 KV heads 分到多卡，单卡约为逻辑总量除以 TP size。但实际显存还包含模型权重、CUDA graph、临时 activation、通信 buffer、allocator 对齐与分页尾块，所以公式不能直接当作 OOM 边界。

## 3. 可执行估算器

例如一个 24 层、8 个 KV heads、head dimension 128 的模型，32 条并发序列各驻留 4096 token，使用 bf16：

```bash
python scripts/estimate_kv_cache.py \
  --layers 24 \
  --tokens 4096 \
  --kv-heads 8 \
  --head-dim 128 \
  --batch 32 \
  --dtype bf16 \
  --tensor-parallel-size 2
```

先用公式做容量规划，再用服务启动日志中 vLLM 给出的 KV block 数和实测 `nvidia-smi` 峰值校验。

## 4. PagedAttention 的工程意义

传统做法若为每条请求预留连续的最大长度缓存，会产生内部浪费；不同寿命请求反复进出也会产生外部碎片。vLLM 把 KV cache 划分为固定 token 数的物理块，并通过逻辑块表映射序列：

- 请求按实际增长申请块，而不是先占满最大长度；
- 物理块无需连续，降低外部碎片；
- 最后一块仍有少量内部浪费，浪费上界与 block size 有关；
- prefix caching 可让相同前缀引用相同的只读物理块。

PagedAttention 改善的是缓存管理与可服务批量，不会改变单个有效 token 的理论 K/V 元素数。

## 5. 从容量到性能

`gpu_memory_utilization` 越高，通常能分配更多 KV blocks、支持更高并发或更长上下文，但给 CUDA graph、临时 workspace 和其他进程留下的余量更少。并发提升时 continuous batching 能填满 GPU，使总 tokens/s 上升；同时请求排队和每轮 batch 变大，TTFT、ITL 与 p95 往往也会上升。

所以服务容量不能只看“能装多少 token”，必须联合观察：

```text
有效 KV 容量 + output tokens/s + request/s + TTFT + ITL/TPOT + p95 + OOM
```
