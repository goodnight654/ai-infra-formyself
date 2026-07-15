# KVForge 最终推理系统报告

生成日期：2026-07-15

正式 M5 实现 commit：`308c0d4d32a907bc33c3efdfbbe4f5d60469b39e`

统一结果：`benchmarks/results.parquet`（136 rows / 52 columns）

请求级证据：`benchmarks/raw_requests.jsonl`（1,424 rows）

## 1. 结论

KVForge 已在双 RTX PRO 6000 Blackwell 的真实 vLLM 服务上完成 Single、TP2、独立 Replica
DP2、Prefix Cache、三种 Router、BF16/FP8 KV、Chunked Prefill 和混合流量实验。正式请求
均为 HTTP 真实请求，所有请求级 TTFT、token arrival、E2E、cache、replica 和 NVML 证据均保留。

最重要的机器特定结论是：本地 Qwen2.5-0.5B 能轻松放入单卡，且双卡仅通过 PCIe/PHB
互联，因此 DP2 在 concurrency 32 达到 4,671.09 output token/s，比 TP2 的 3,460.14 高
35.0%；TP2 不应作为小模型默认配置。

![推理后端与放置](../figures/m5_backend_placement.png)

## 2. E1：Transformers generate 与 vLLM Rollout

正式 workload 为 8 个数学 prompts，每题 4 generations、最多 24 completion tokens；两个
后端先做两轮完整形状 warmup，再重复 5 次。

| 后端 | Mean token/s | Median token/s | Std token/s |
| --- | ---: | ---: | ---: |
| Transformers | 447.93 | 447.94 | 1.50 |
| vLLM | 1,928.12 | 2,027.62 | 207.55 |

vLLM 平均为 Transformers 的 4.30×。关键不是只换了 model loader：KVForge 会把不同 prompt
group 并发提交给 vLLM，使其跨请求 continuous batch；每个 group 内的 4 条 completion 仍保留
独立 GRPO group 语义。优化前串行 HTTP 的诊断结果仅为 310.78 token/s，已单独保存在
`artifacts/m5_e1_serialized_client_baseline.json`，不进入最终主表。

## 3. E2：Single、TP2 与 DP2

| Concurrency | Single | TP2 | DP2 | DP2 / TP2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 171.94 | 125.75 | 174.00 | 1.38× |
| 8 | 1,158.47 | 879.97 | 1,234.62 | 1.40× |
| 32 | 4,151.30 | 3,460.14 | 4,671.09 | 1.35× |

数值是 output token/s。concurrency 32 时 DP2 p95 TTFT 为 42.52 ms、p95 ITL 为 6.53 ms；
TP2 分别为 51.50 ms 和 8.67 ms。DP2 避免每层跨 PCIe tensor-parallel communication，但
每张卡都复制完整权重。若模型单卡放不下，TP2 仍是容量上的必要选择；本项目没有把模型
规模推断伪装成未跑过的 70B 实测。

## 4. E3：Prefix Cache 从何时有效

每轮 16 请求、2 个 prefix groups、128-token variable suffix，先 reset cache；Off/On 各重复
两次。下面是 concurrency 8 的均值：

| Shared prefix | On hit rate | Off p95 TTFT | On p95 TTFT | 改善 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 43.75% | 25.21 ms | 20.86 ms | 17.3% |
| 512 | 70.00% | 27.27 ms | 22.30 ms | 18.2% |
| 1,024 | 77.78% | 37.76 ms | 27.13 ms | 28.1% |
| 2,048 | 82.35% | 70.64 ms | 29.02 ms | 58.9% |

“开始命中”和“产生足够大收益”不是同一件事。本机 128 tokens 已有可测改善，但真正拉开
差距的是 concurrency 8 下的 1K–2K 公共前缀。concurrency 1 的绝对 prefill 很短，收益接近
毫秒级噪声。

![缓存与路由](../figures/m5_prefix_routing.png)

## 5. E4：Prefix-Affinity 的局部性与热点

| Router | Cache hit | p95 TTFT | Output token/s | Replica 分布 |
| --- | ---: | ---: | ---: | --- |
| Round-Robin | 76.56% | 70.80 ms | 1,176.03 | 24 / 24 |
| Least-Queue | 76.56% | 66.07 ms | 1,210.34 | 24 / 24 |
| Prefix-Affinity | 82.03% | 68.14 ms | 1,173.70 | 32 / 16 |

Prefix-Affinity 提高 5.47 percentage points 的 cache hit，并使 3 个 route keys 不再跨 Replica；
代价是 2:1 热点。尾延迟没有差于 Round-Robin，但比 Least-Queue 高 3.1%。因此生产路由不应
只最大化 prefix affinity；queue/KV watermark/request cost 权重必须保留。

## 6. E5：BF16 与 FP8 KV

vLLM 在相同 22.36 GiB KV memory budget 下实测：

| KV dtype | Capacity | Mean output token/s | Exact answer | Text match vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1,953,856 | 2,148.75 | 50.0% | 100% |
| FP8 default scale | 3,907,728 | 2,139.50 | 50.0% | 68.75% |
| FP8 dynamic scale | 3,907,728 | 2,085.41 | 6.25% | 0% |

FP8 的容量精确增加 100%，吞吐没有明显提升。Default scale 保持本小型 exact-answer probe
的总体准确率，但 5/16 文本发生变化，aligned tokens 的 mean absolute log-prob delta 为
0.15996，最大 2.0034。

本地 checkpoint 不包含任何 K/V scale tensor。vLLM 0.25.1 的 deprecated
`--calculate-kv-scales` 在先运行合成吞吐负载后造成明显质量崩坏；它不是可靠的、可移植的
离线 calibration 证据。因此最终决策是：FP8 default 可作为“容量候选”，但上线前必须用
真实任务/长上下文质量集；当前 dynamic-scale 变体明确不通过质量 gate。

![KV 精度](../figures/m5_kv_precision.png)

## 7. E6：Chunked Prefill

8K、16K、32K 输入，concurrency 1/2，Off 与 2K/4K/8K/16K token budget 都重复两次。
32K、concurrency 2 的结果：

| Variant | p95 TTFT | p95 ITL |
| --- | ---: | ---: |
| Off | 489.85 ms | 13.24 ms |
| Budget 2K | 609.68 ms | 13.54 ms |
| Budget 4K | 522.09 ms | 13.23 ms |
| Budget 8K | 500.30 ms | 12.52 ms |
| Budget 16K | 489.51 ms | 13.00 ms |

此 workload 是同质 long prefill，没有同时排队的 decode 可保护；2K budget 多次切片反而让
TTFT 增加 24.5%。8K budget 给出略低 ITL，但不是免费收益。Chunked Prefill 的优势应在混合
decode/prefill 到达流中评估，不能从“decode priority”原理直接推断每个 workload 都更快。

![Chunked Prefill](../figures/m5_chunked_prefill.png)

## 8. W5：混合流量稳定性

W5 每轮 20 请求：50% 128-token short、30% 8K long、20% 2,048-token shared prefix，
concurrency 8、output 128，重复三轮且每轮先 reset。

- Mean total throughput：27,650.27 token/s；
- Mean output throughput：1,137.87 token/s；
- Mean p95 TTFT / ITL / E2E：108.31 / 5.64 / 789.34 ms；
- Prompt cache hit：24.38%；
- Failed requests：0。

三轮总吞吐在 27,457.72–27,792.87 token/s，说明该配置在当前温度/功率状态下稳定。

![混合流量](../figures/m5_mixed_traffic.png)

## 9. 证据边界

- 主模型只有 0.5B；本报告给出当前主机的真实边界，不伪造大模型 benchmark。
- E1 比较项目实际 GRPO client path；不是所有 Transformers/vLLM API 的理论上限。
- E5 只有 16 个确定性数学 prompts，不能替代完整语言质量与长上下文检索评测。
- E6 是 closed-loop 合成请求，不包含真实 Poisson arrival；W5 补了异构长度但仍是固定批次。
- 所有聚合数字可从 `raw_requests.jsonl` 与 `results.parquet` 追到 source artifact。
