# G01–G02 自动放置与 KV 自动调参报告

日期：2026-07-15

## 结论

G01 Hardware-Aware 自动 Placement 和 G02 `KVAutoTuner` 已实现并在当前双卡主机上完成
第一轮真实验收。自动放置器从硬件、模型与 workload 参数计算容量并选择 Single、DP 或 TP；
自动调参器逐个启动真实 vLLM 服务，执行 warmup 和请求级 benchmark，在 SLO、零错误与零
OOM 约束内选择 goodput 最高的配置。

本轮实现分别绑定 commit `9be6839efe344ea9993b9dc2f6db0d99bde8f3c9`（G01 artifact）
和 `8412150bd4aa2154f92c972ecf047d7cd9742142`（G02 候选运行）。正式 artifact 没有
绑定运行后新增的文档提交，避免把未运行代码伪装成实测代码。

## G01：自动 Placement

放置器读取 `artifacts/hardware_manifest.json` 与 `artifacts/model_manifest.json`，结合并发、
输入/输出长度、目标与显存利用率计算候选。简化的容量边界为：

```text
Single/DP 每卡需求 = 模型权重 × 1.15 + workload KV bytes
TP 每卡需求        = ceil((模型权重 + workload KV bytes) / GPU 数) + 2 GiB workspace
可用显存           = 每卡物理显存 × gpu_memory_utilization
```

`artifacts/g01_auto_placement_matrix.json` 保存了三个可审计场景：

| 场景 | 证据范围 | 自动决策 | 原因 |
| --- | --- | --- | --- |
| Qwen2.5-0.5B，吞吐目标，并发 32 | 当前真实硬件和模型 manifest | DP2 | 单卡可放下；独立副本避免 PCIe 逐层通信 |
| Qwen2.5-0.5B，延迟目标，并发 1 | 当前真实硬件和模型 manifest | Single | 单副本满足容量与低并发需求 |
| 110 GiB 权重容量边界 | 反事实输入，仅覆盖决策逻辑 | TP2 | Single/DP 每卡超容量，TP2 可放下 |

第三行不是 110 GiB 模型性能实验。它只证明相同真实硬件边界下，决策器会在单卡放不下时
转向 TP；真实的大模型加载与性能证据仍属于 G20。

## G02：KVAutoTuner

工作负载为 input 512、output 128、并发 8、16 个请求。搜索轴是：

- `gpu_memory_utilization`：0.20、0.25；
- `max_num_seqs`：64、128；
- `max_num_batched_tokens`：4,096、8,192；
- `block_size=16`、BF16/auto KV、Chunked Prefill On、Prefix Cache On。

约束是 p95 TTFT 不超过 100 ms、p95 ITL 不超过 10 ms、p95 E2E 不超过 5,000 ms，
且请求错误与 OOM 都必须为零。八个候选都真实启动服务并通过约束：

| ID | Memory util | Seqs | Token budget | Goodput req/s | Total tok/s | p95 TTFT ms | p95 ITL ms | p95 E2E ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kv-0000 | 0.20 | 64 | 4,096 | 10.911 | 6,982.79 | 24.66 | 5.42 | 711.12 |
| kv-0001 | 0.20 | 64 | 8,192 | 10.003 | 6,401.68 | 34.42 | 5.93 | 782.30 |
| kv-0002 | 0.20 | 128 | 4,096 | 10.831 | 6,931.81 | 36.97 | 5.46 | 728.37 |
| **kv-0003** | **0.20** | **128** | **8,192** | **10.931** | **6,995.91** | **25.29** | **5.43** | **708.07** |
| kv-0004 | 0.25 | 64 | 4,096 | 10.876 | 6,960.47 | 23.64 | 5.47 | 711.65 |
| kv-0005 | 0.25 | 64 | 8,192 | 10.166 | 6,506.51 | 31.92 | 5.83 | 769.35 |
| kv-0006 | 0.25 | 128 | 4,096 | 9.553 | 6,114.20 | 36.39 | 6.23 | 825.76 |
| kv-0007 | 0.25 | 128 | 8,192 | 9.902 | 6,337.21 | 25.89 | 6.06 | 791.51 |

选择器因此选中 `kv-0003`。它不是每个延迟指标都最小，而是在满足所有约束后 goodput
最高；这是约束优化而不是单指标排序。

## 失败处理与可追溯性

每个候选都会保存服务日志、请求 JSONL、NVML 采样、聚合 summary 和一条候选记录。启动
失败、请求错误、OOM、缺少 summary 或违反 SLO 都会保留为不可行记录及 rejection reasons，
不会从搜索结果中静默删除。主证据入口为：

- `artifacts/g01_auto_placement_matrix.json`；
- `artifacts/g02_kv_autotuner_summary.json`；
- `benchmarks/raw/g02_kv_autotuner_candidates.jsonl`；
- `benchmarks/raw/g02_autotuner/`。

## 边界与后续

本次 KV 搜索只覆盖 Qwen2.5-0.5B、一个 workload、单轮 16 请求；候选间差距很小，不能
外推成稳定的生产最优值。G19 仍需为全部配置补 warmup、多轮重复、均值/方差与完整镜像
provenance。G20 仍需用单卡放不下的真实模型验证 TP 决策。本报告只关闭 G01 和 G02，
不改变这些后续条目的待办状态。
