# M2 KV Control Plane 实验报告

生成日期：2026-07-15

正式数据：`benchmarks/processed/m2_kv_control_summary.json`

请求级数据：`benchmarks/raw/m2/`

版本隔离证据：`artifacts/m2_policy_isolation.json`

## 1. 结论

M2 已完成可持久化 Policy Version、vLLM `cache_salt`、显式 Prefix Cache Reset、
KV 预算校准、三种双副本路由、Prometheus 抓取与请求级路由审计。

在 2,048-token 输入、其中 1,792 tokens 为公共前缀、3 个前缀组、并发 8、
每种策略 48 个请求的正式实验中：

| 路由策略 | 成功/总数 | vLLM token 命中率 | 公共 key 跨副本分裂 | p95 TTFT | 输出吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round-Robin | 48/48 | 76.56% | 3/3 | 70.80 ms | 1176.03 token/s |
| Least-Queue | 48/48 | 76.56% | 3/3 | 66.07 ms | 1210.34 token/s |
| Prefix-Affinity | 48/48 | 82.03% | 0/3 | 68.14 ms | 1173.70 token/s |

相对 Round-Robin，Prefix-Affinity 的 token 命中率增加 **5.47 个百分点**，
p95 TTFT 降低 **3.76%**，但输出吞吐反而降低 **0.20%**。Least-Queue 在本轮得到
最低 p95 TTFT 和最高吞吐，却没有提高缓存命中。这里的命中率直接来自 vLLM
Prometheus 的 `prefix_cache_hits / prefix_cache_queries`，且与 OpenAI usage 返回的
`cached_tokens / prompt_tokens` 完全一致。单轮数据只能证明缓存局部性机制有效，
不能证明 Prefix-Affinity 已带来稳定性能增益。

![M2 路由与缓存对比](../figures/m2_prefix_routing_comparison.png)

## 2. 实验设计

- 模型：本地 Qwen2.5-0.5B-Instruct，BF16。
- 放置：两个独立 vLLM 实例，每张 GPU 一个实例。
- Prefix Cache：开启；Chunked Prefill：开启；Eager Mode：开启。
- Prompt：2,048 tokens，其中前 1,792 tokens 按 3 个组共享，后 256 tokens 唯一。
- 输出：固定 32 tokens；并发 8；每组 48 个正式请求；无 warmup。
- 所有策略使用同一模型、同一端口拓扑和同一 SLO。
- 每种策略均重启两个后端，并从全新 Policy State 开始，避免跨组污染。

Round-Robin 与 Least-Queue 都把 3 个公共前缀复制到两个副本，因此每个 key
有两份冷启动。Prefix-Affinity 的 3 个 key 均未跨副本，45/48 次请求命中了
代理维护的已有 owner（其余 3 次是每个 key 的首次建立）。一致性哈希把两个 key
放到 replica-0、一个 key 放到 replica-1，因此请求分布为 32/16；这是提高局部性
带来的负载倾斜，后续 M3/M5 压力实验必须继续评估。

## 3. 路由打分与可观测性

Prefix-Affinity 使用以下得分：

```text
score = 2.0 * prefix_affinity
        - 0.2 * normalized_queue_depth
        - 0.4 * kv_usage_watermark
        - 0.1 * normalized_request_cost * replica_cost_multiplier
```

每个决定写入 JSONL，包含 policy version、route key、候选副本全部得分及四个分项、
最终副本、是否 owner hit 和上游状态。公共 `/metrics` 同时暴露 KVForge 路由计数、
队列、水位、Policy Version，以及从两个 vLLM 实例聚合的 Prefix Cache 指标。

三组实验的 sampled eviction count 均为 40，且无 OOM、无请求错误。这个值来自
vLLM 的 KV block eviction histogram count；三组完全相同，当前实验没有证据表明
任一路由减少了 eviction。不能把它解释成显存不足或性能改进。

## 4. KV 容量估算校准

模型结构公式得到 BF16 KV 大小 12,288 bytes/token。vLLM 每个单卡实例 profile：

- Available KV cache memory：22.36 GiB；
- GPU KV cache size：1,953,856 tokens；
- 理论/实测校准比例：1.000005；
- 90% 安全系数、2,048 输入 + 32 输出下，估计最大驻留并发：845。

845 是仅按 KV token capacity 计算的上界，不包含调度、激活、临时 kernel workspace、
延迟 SLO 或 `max_num_seqs=128` 限制，因此不是可直接部署的并发配置。

## 5. Policy Version 与 Reset 正确性

同一个 2,048-token Prompt 的验证顺序与结果：

| 步骤 | Policy | cached tokens | 解释 |
| --- | ---: | ---: | --- |
| 旧版本首次探测 | 0 | 1792 | 命中主实验留下的公共前缀 |
| 旧版本再次请求 | 0 | 2032 | 同一完整 block 前缀已热 |
| 更新版本但不 Reset，首次请求 | 1 | 0 | 新 `cache_salt` 隔离旧 KV |
| 新版本再次请求 | 1 | 2032 | 新版本自己的 KV 可以复用 |
| 显式 Reset 后请求 | 1 | 0 | 两个后端均 HTTP 200，缓存被清空 |

旧、新 route key 与 cache salt 均不同，`salt_isolation_pass=true`、
`reset_pass=true`。这证明 KVForge 不会把旧 Policy KV 当成新 Policy KV 使用。
初始 `weight_hash` 是对本地 safetensors 内容计算的 SHA-256，不是文件名或占位符。

## 6. 证据边界

- 当前模型只有 0.5B，结果不能外推到 7B/14B。
- 当前只有 3 个等频前缀组；真实流量的 Zipf 分布会改变负载倾斜。
- 当前是 Eager Mode 单次 48 请求快照，不是统计显著性结论；M5 会重复运行。
- M2 只验证版本/缓存控制面，不声称已经完成真实 RL 权重更新；权重传输与回滚属于 M4。
- 开发缓存端点仅绑定 `127.0.0.1`；vLLM 明确将其标为不可公开暴露的开发接口。
