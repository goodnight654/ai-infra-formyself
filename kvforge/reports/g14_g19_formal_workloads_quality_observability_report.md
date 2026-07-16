# G14–G19 完整 Workload、FP8 质量门与系统观测验收报告

日期：2026-07-16

正式实现与实验 commit：`47f83185d701cfbc4102dcfe3d6f4d37d81ed38a`

## 结论

G14–G19 已完成代码、单元测试、真实 GPU 运行、请求级 JSONL/Parquet、系统时序、聚合 artifact、
失败实验保留、报告和零基础教程。正式矩阵全部绑定同一干净 commit，最终结果为：

| 条目 | 覆盖 | 正式结果 |
| --- | --- | --- |
| G14 / W1 | input 128/512、output 128、并发 1/4/16、每格 3 次 | 18/18 单元通过，384 个计量请求失败为 0 |
| G15 / W3 | prefix 2K/8K/16K、suffix 128/512、共享 25/50/75/100%、4 个策略、每格 3 次 | 288/288 单元通过，2,304 个请求失败为 0 |
| G16 / W4 | 原生 `n=2/4/8/16`、Prefix Off/On、每格 3 次 | 24/24 单元通过，72 个请求组失败为 0 |
| G17 | BF16、FP8 default、FP8 dynamic，PPL/生成/logprob/数学/长检索 | 覆盖门通过；仅 FP8 default 通过生产质量门 |
| G18 | GPU/SM/HBM/带宽/功耗/温度/KV/抢占/重算/淘汰/NCCL | 3/3 压测通过，精确捕获重算 token |
| G19 | warmup、3 次重复、均值/方差/CI95、commit/依赖/container/raw | 所有方法学门通过 |

这里的“G17 覆盖门通过”不表示所有 FP8 方案都可部署。`fp8_calibrated` 在当前 vLLM/Qwen 组合中
发生严重质量退化，正式 artifact 明确把它判为失败候选；只有 `fp8_default` 三次均通过预声明
质量阈值。

## 证据入口

- `artifacts/g14_w1_matrix.json`
- `artifacts/g15_w3_matrix.json`
- `artifacts/g16_w4_matrix.json`
- `artifacts/g17_fp8_quality_gate.json`
- `artifacts/g18_system_observability.json`
- `artifacts/g19_experiment_methodology.json`
- `benchmarks/raw/g14_g19/47f83185d701/`

正式 raw 目录包含 1,699 个文件、333 份 request JSONL、333 份 Parquet、333 份 summary；请求
JSONL 共 2,808 行。G15 的两类 DP router 决策另保存为：

- `benchmarks/raw/g14_g19/g15_round_robin_routes.jsonl`
- `benchmarks/raw/g14_g19/g15_prefix_affinity_routes.jsonl`

## 实现范围

### 统一 workload 与统计

`kvforge/benchmark/workloads.py` 新增精确 token 长度和 W3 共享比例构造器。构造器不把“25%”
解释为随机概率，而是生成可审计的确定请求数；每条请求带 prefix/suffix 长度、共享身份和策略
metadata。

`kvforge/benchmark/runner.py` 新增：

- 固定 seed、temperature、top-p；
- warmup 后 cache reset；
- 首批请求顺序播种，保证共享前缀确实先建立 owner；
- Prometheus 与 NVML 同窗口采样；
- JSONL、Parquet、NVML、Prometheus 和 summary 同 run id 保存。

`kvforge/benchmark/provenance.py` 记录 commit、branch、dirty 状态、Python、依赖、CUDA、主机、
容器或明确的 bare-metal 值，以及输入配置和数据的 SHA256。

### FP8 质量套件

`kvforge/benchmark/fp8_quality.py` 同时执行：

1. 16 个固定 seed 生成 prompt，比较 text/token exact match；
2. 对齐生成 token 的 logprob 差；
3. 8 篇固定 corpus 的 teacher-forced logprob 与 perplexity；
4. 16 道数学题 exact match；
5. 2K/8K/16K × 25/50/75/100% depth 的 12 个 needle/retrieval case。

阈值在正式实验前固化在代码和 artifact 中，不能看到结果后临时放宽。

### 精确 preemption recompute 指标

第一次 G18 压测能看到 `vllm:num_preemptions_total=1`，但 vLLM 0.25.1 的公开 prompt counter
没有重复 prefill，错误估算得到 `recomputed_tokens=0`。该失败保存在：

- `artifacts/g18_recomputed_metric_gap_failure.json`
- `benchmarks/raw/g14_g19/20b1b1486010/g18/`

源码审计确认 vLLM 调度器已维护：

```text
preempted_queries
preempted_hits
```

KVForge 随后通过 vLLM 官方 `vllm.stat_logger_plugins` 入口注册
`PreemptionRecomputeStatLogger`，导出：

```text
kvforge:preempted_requests_total
kvforge:preempted_query_tokens_total
kvforge:preempted_hit_tokens_total
kvforge:recomputed_tokens_total
```

正式定义为：

```text
recomputed_tokens = preempted_query_tokens - preempted_hit_tokens
```

这是调度器在被抢占请求重新准入时实际需要重新计算的 token，不是用原始 prompt 长度估算。

## G14：W1 短请求完整矩阵

固定条件：output 128、无共享、temperature 0、top-p 1、每格 4 个 warmup、3 次计量。

| Input | 并发 | 输出 token/s 均值 | P95 TTFT 均值 | P95 E2E 均值 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 172.06 | 15.80 ms | 759.78 ms |
| 128 | 4 | 616.80 | 26.29 ms | 833.52 ms |
| 128 | 16 | 2,420.43 | 28.97 ms | 825.15 ms |
| 512 | 1 | 170.61 | 15.32 ms | 759.35 ms |
| 512 | 4 | 629.41 | 25.59 ms | 807.86 ms |
| 512 | 16 | 2,354.51 | 41.89 ms | 848.67 ms |

并发 16 相对并发 1 显著提高总吞吐，但 512-token 输入的 P95 TTFT 从 15.32 ms 增至
41.89 ms。吞吐提升不等于单请求延迟也改善。

## G15：W3 前缀共享与路由

正式矩阵：

```text
3 prefix lengths × 2 suffix lengths × 4 sharing ratios
× 4 variants × 3 repeats = 288 records
```

四个 variant：

1. `prefix_off`：负对照；
2. `prefix_on`：单实例 Prefix Cache；
3. `dp_round_robin`：双副本轮询；
4. `dp_prefix_affinity`：双副本前缀归属路由。

总体结果：

| 指标 | 值 |
| --- | ---: |
| Prefix Off 平均 token hit rate | 0 |
| Prefix On 平均 token hit rate | 0.4691 |
| Round-Robin owner hit rate | 0 |
| Prefix-Affinity owner hit rate | 0.5000 |

代表性 128-token suffix：

| Variant | Prefix | 共享 | Cache hit | Owner hit |
| --- | ---: | ---: | ---: | ---: |
| Round-Robin | 2K | 25% | 0 | 0 |
| Prefix-Affinity | 2K | 25% | 0.118 | 0.125 |
| Round-Robin | 2K | 100% | 0.706 | 0 |
| Prefix-Affinity | 2K | 100% | 0.824 | 0.875 |
| Round-Robin | 16K | 25% | 0 | 0 |
| Prefix-Affinity | 16K | 25% | 0.124 | 0.125 |
| Round-Robin | 16K | 100% | 0.744 | 0 |
| Prefix-Affinity | 16K | 100% | 0.868 | 0.875 |

25% 共享时共有两个共享请求。Round-Robin 把它们送到不同副本，所以第二个请求无法复用第一个
副本的 KV；Prefix-Affinity 则把相同 prefix identity 发往同一 owner。这是路由策略产生真实
效果的机制证据，而不只是最终吞吐表。

## G16：W4 原生 GRPO 多生成

正式调用 OpenAI-compatible API 的原生 `n` 参数，不是客户端把同一请求复制 `n` 次。每个
request group 保存所有 choice 的 token 到达时间、group TTFT、choice TTFT、E2E 和输出。

| Prefix | n | Rollout/s 均值 | 标准差 | Prompt cache hit |
| --- | ---: | ---: | ---: | ---: |
| Off | 2 | 2.448 | 0.004 | 0 |
| Off | 4 | 4.257 | 0.035 | 0 |
| Off | 8 | 9.647 | 0.114 | 0 |
| Off | 16 | 19.198 | 0.063 | 0 |
| On | 2 | 2.164 | 0.364 | 0.646 |
| On | 4 | 4.810 | 0.038 | 0.646 |
| On | 8 | 9.591 | 0.196 | 0.646 |
| On | 16 | 19.197 | 0.175 | 0.646 |

Prefix On 的 `n=2` 第一轮为 1.65 rollout/s，后两轮约 2.42，导致标准差较大；原始波动没有
删除。`n=4` 受益明显，`n=8/16` 与 Off 基本持平。这里能证明 cache 生效和原生 `n` 可扩展，
不能外推为所有 `n` 都必然加速。

## G17：FP8 KV Cache 质量门

三次重复完全一致：

| Variant | PPL | 数学 exact | 12-case retrieval | 结论 |
| --- | ---: | ---: | ---: | --- |
| BF16 KV | 147.6849 | 0.5000 | 1.0000 | 基线 |
| FP8 default | 157.5340 | 0.5000 | 1.0000 | 3/3 通过 |
| FP8 dynamic scale | 2,212.5106 | 0.0625 | 0 | 3/3 失败 |

FP8 default 相对 BF16：

- PPL 相对增加 6.669%，低于 10% 阈值；
- 固定生成 text/token exact match 均为 68.75%，高于 50% 阈值；
- 对齐生成 token mean/max logprob 差为 0.160/2.003；
- teacher-forced mean/max logprob 差为 0.283/2.525；
- 数学与 retrieval 无下降。

动态 scale 路径 text/token exact 都为 0，没有任何生成 prompt 可做 aligned generation logprob
比较；teacher-forced mean/max 差为 3.089/15.133，PPL 增加 1,398%，数学下降 43.75 个百分点，
检索下降到 0。它是明确的负结果，默认配置不能启用。

## G18：完整系统指标

压力配置：input 7,168、output 1,024、并发 16、请求 16、KV memory utilization 0.03、
KV eviction sample 100%、每轮 2 个 warmup。

| 轮次 | Wall | GPU util mean | Mem controller mean | Modeled GB/s | HBM peak | 重算 token | Eviction samples |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.223 s | 40.22% | 27.14% | 363.60 | 4.24 GiB | 247,185 | 1,374 |
| 2 | 9.154 s | 36.71% | 24.74% | 326.63 | 4.24 GiB | 247,185 | 8,361 |
| 3 | 8.154 s | 41.96% | 28.09% | 366.68 | 4.24 GiB | 247,185 | 8,361 |

每轮均观察到：

```text
public preemption counter = 1
preempted request re-admissions = 181
preempted query tokens = 1,447,457
preempted hit tokens = 1,200,272
recomputed tokens = 247,185
```

第一次 `preemption=1` 与 `re-admissions=181` 并不矛盾：前者是 vLLM 当前公开计数口径，后者
记录被抢占请求随后每次重新准入，单个请求可能反复被抢占。精确 token 恒等式三轮都成立。

其他边界：

- 本机未安装 DCGM，SM Activity 使用 NVML kernel-active interval proxy，报告不会伪装成硬件
  SM occupancy；
- NVML memory utilization 是 memory-controller active 百分比，不是字节带宽；字节/s 另由 vLLM
  modeled read/write counters 计算；
- 压测是单进程 serving，没有 NCCL collective，NCCL 带宽引用 M0 同机三种 collective artifact，
  最大实测 26.46 GB/s；
- 单实例压力下 NCCL bandwidth 为不适用，不能写成“本轮为 0 GB/s”。

## G19：实验方法学

`artifacts/g19_experiment_methodology.json` 验证：

- 固定模型、数据、seed 和 sampling；
- 每个配置先 warmup；
- 每格至少 3 次；
- 聚合含 mean、population std、95% CI half-width、min、max；
- 保存请求级 JSONL 与 Parquet；
- 记录 Git commit；
- 记录 bare-metal/container；
- 记录控制环境与 vLLM 环境依赖版本；
- G14–G18 artifact 的 SHA256、commit 和 pass 状态一致。

当前运行是 bare metal，artifact 显式写入 `NONE_BARE_METAL_HOST`，没有虚构 Docker image。

## 自动测试

当前 vLLM 环境全套结果：

```text
144 passed, 1 skipped
```

唯一 skip 是该 vLLM 环境未安装可选 TRL；G21 已在包含 TRL 的训练环境独立完成真实源码数值对照。
G14–G19 新增测试覆盖：

- exact W3 request ratio；
- Prometheus 多 label 聚合和 counter delta；
- exact preempted query-hit identity；
- vLLM stat logger entry point；
- G18 信号完整性；
- 原生 W4 logical rollout 统计；
- mean/std/CI95；
- 配置到 vLLM flag 的映射。

## 一键复现

先保证 vLLM 环境安装当前项目 entry point：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip install --no-deps -e .
```

运行单元测试：

```bash
env -u LD_LIBRARY_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../.venv-vllm/bin/python -m pytest -q
```

正式矩阵要求工作区干净：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py --repeats 3
```

若只调试一组，可以使用：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups pressure --repeats 1
```

调试结果不能替代正式 `--repeats 3` 和 `finalize`。

## 已证明与未证明

已证明：

- 当前 Qwen2.5-0.5B-Instruct、vLLM 0.25.1、双 RTX PRO 6000 主机上的完整 G14–G19；
- W3 prefix-affinity 对独立 DP replica 的缓存归属作用；
- W4 原生 `n` 多生成与 request-group 指标；
- 默认 FP8 KV 在声明门槛内，动态 scale 在当前组合不可部署；
- 压力下的真实抢占、精确重算和 KV 淘汰观测。

未证明：

- 这些绝对吞吐可直接迁移到其他 GPU、模型或 vLLM 版本；
- FP8 default 对任意领域数据、任意 70B 模型都安全；
- NVML activity proxy 等同于 DCGM 的 SM occupancy；
- prefix-affinity 在无限 cardinality、跨机或共享远程 KV 场景仍是最佳路由；
- 单实例 G18 压测代表 TP/DP collective 带宽。

这些边界会在 G20 的模型容量策略和 G22 的 Policy Cache fault injection 中继续验证。
