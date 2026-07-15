# 教程 08：从零设计消融实验、生成 Parquet 与读懂 Grafana

本章教你把“我觉得某优化更快”变成可复核的系统实验。即使你没学过统计学，也能按固定
步骤建立 baseline、控制变量、保存请求级证据、判断异常，并从原始 JSONL 生成最终报告。

## 1. 本章完成标准

完成后你应能：

1. 解释 baseline、variant、workload、warmup、repetition 的区别；
2. 运行 E1–E8 中任意一组而不污染其他组；
3. 从 request JSONL 手算 TTFT、ITL、E2E 和 cache hit；
4. 判断一个“更快”数字是否其实来自缓存、冷启动或不同输出长度；
5. 生成 `results.parquet`、`raw_requests.jsonl` 和六张最终图；
6. 导入 Grafana Dashboard 并把 live metrics 与 offline benchmark 区分开。

## 2. 消融实验是什么

消融（ablation）不是把所有开关一起改。它问一个明确问题：

```text
除目标变量外，其他条件尽可能相同；结果差异有多大，重复后是否稳定？
```

例如 E3：

```text
不变：模型、GPU、并发、输入/输出长度、prefix groups、seed、采样参数
变化：enable_prefix_caching = false / true
每轮前：reset cache
重复：2 次
```

若 On 用 2K prompt、Off 用 128 prompt，结论没有意义。若 On 先跑过 warm cache 而 Off 是
cold，也是在比较不同 workload。

## 3. 五类数据不要混淆

- Config：实验计划，如 concurrency、token budget、dtype；
- Raw request：每个请求的时间戳、token arrivals、cache、replica；
- Summary：由同一批 raw requests 聚合的 p50/p95/p99 和 throughput；
- System sample：NVML/Prometheus 的显存、功率、queue/KV；
- Report：对以上证据的解释和限制。

报告不是数据源。图表也不是数据源。KVForge 最终主表的每行都有 `source_artifact`，可反向
找到请求 JSONL。

## 4. 先检查正式实现 commit

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
git rev-parse HEAD
jq .implementation_commit benchmarks/processed/m5_experiment_runs.json
```

正式 M5 artifact 绑定 `308c0d4...`。当前 HEAD 可能更新了 report/tutorial；这不矛盾，但
正式结果必须保留实际运行代码的 commit。若 runner 发现已有 artifact 属于另一 commit，会
拒绝追加，要求先归档旧结果。

## 5. 运行 M5 Runner

完整运行：

```bash
env -u LD_LIBRARY_PATH \
../.venv-vllm/bin/python scripts/run_m5_ablation_matrix.py
```

只运行一组：

```bash
env -u LD_LIBRARY_PATH \
../.venv-vllm/bin/python scripts/run_m5_ablation_matrix.py --groups e3
```

可选值：`e1,e3,e5,e6,w5,e7,e8`。E2 来自 M1，E4 来自 M2，因为它们已经是同一模型/机器
上的正式实验，不为“凑 M5”重复消耗 GPU。

Runner 的 context manager 会：启动服务 → 等 `/health` → 执行 workload → 终止整个进程组
→ 复制 engine log。异常也走 `finally`，因此不应留下 GPU orphan。

## 6. E1：为什么完整形状 Warmup 很重要

E1 初版只 warm 一个 prompt，正式第一轮 vLLM 为 88.8 token/s，后续超过 1,400；原因是
一请求 warmup 没有初始化 8-request continuous-batch shape。修正后两个后端各 warm 两轮完整
8 prompts × 4 generations，再测 5 次。

查看数据：

```bash
jq '.groups.e1.aggregate' benchmarks/processed/m5_experiment_runs.json
```

如果你的 shell 中 jq 把 `.e1` 解析异常，用 bracket：

```bash
jq '.groups["e1"].aggregate' benchmarks/processed/m5_experiment_runs.json
```

不要删掉不利重复。报告 mean、median、std，并保留所有 5 个 values。

## 7. E3：Prefix Cache 的控制变量

正式矩阵：

```text
cache: off / on
prefix: 128 / 512 / 1024 / 2048
concurrency: 1 / 8
repetitions: 2
requests per run: 16
```

每轮调用 `/reset_prefix_cache`。Public vLLM endpoint 只在 dev mode 注册；服务必须绑定
localhost。查看某个 run：

```bash
find benchmarks/raw/m5/e3/on -name '*summary.json' | head
jq '{benchmark, p95_ttft_ms, prompt_cache_hit_rate, artifacts}' \
  "$(find benchmarks/raw/m5/e3/on -name '*summary.json' | head -1)"
```

Prefix hit rate 的分母是 prompt tokens，不是 request count。因为 vLLM 只复用完整 block，
共享 128 tokens 不保证 100% token hit；suffix 和第一个 cold request 都计入分母。

## 8. E5：容量指标必须带质量 Gate

三个服务配置只改变 KV dtype/scale：

```text
BF16 (auto)
FP8 default scale
FP8 calculate_kv_scales
```

容量来自 engine log 的真实 profiling：

```bash
rg 'Available KV cache memory|GPU KV cache size' \
  benchmarks/raw/m5/servers/e5-*-engine.log
```

质量 probe 对 16 个 prompts 用 temperature 0、相同 seed、返回 token ids 和 logprobs。比较：

- 文本完全一致率；
- token ids 完全一致率；
- token 对齐时的 logprob delta；
- 数学 exact-answer rate。

当前 dynamic scale 明显失败。不要因为 variant 名叫 calibrated 就假设它更好；本地 model
safetensors 中没有 scale tensor，且 vLLM flag 已 deprecated。名字是计划，数据才是结论。

## 9. E6：看 TTFT 也要看 ITL

Chunked Prefill 将长 prompt 切成多个 scheduler iterations。小 budget 可能让 decode 更快插入，
但也会增加 long request 完成 prefill 的轮数。

查看 32K、concurrency 2：

```bash
jq '.e6_32000_tokens_concurrency_2' \
  benchmarks/processed/m5_final_summary.json
```

2K budget 的 TTFT 比 Off 更高；8K 的 ITL 略低。若只报告 ITL，会隐藏 TTFT 代价；只报告总
token/s，也会隐藏交互延迟。

## 10. W5：异构请求为什么要真正混在一起

`build_mixed_workload(20)` 产生：

```text
10 short: 128 input
6 long: 8192 input
4 shared-prefix: 2304 input，其中 2048 shared
```

代码按 short/long/shared 交错发出，不是先跑三组 homogeneous benchmark 再平均。Request ID
带 workload label，最终 consolidated JSONL 也保留它。

验证比例：

```bash
../.venv-vllm/bin/python - <<'PY'
import json
from collections import Counter
from pathlib import Path
p = next(Path('benchmarks/raw/m5/w5').glob('*requests.jsonl'))
rows = [json.loads(x) for x in p.read_text().splitlines()]
print(Counter(row['workload'] for row in rows))
PY
```

## 11. 手算一个 Request 的指标

从最终 JSONL 取第一条 serving request：

```bash
sed -n '1p' benchmarks/raw_requests.jsonl | jq .
```

字段：

```text
ttft = ttft_s × 1000
e2e  = e2e_s × 1000
ITL_i = arrival[i] - arrival[i-1]
TPOT = (e2e - ttft) / (completion_tokens - 1)
```

用 Python复核：

```bash
python - <<'PY'
import json, statistics
r = json.loads(open('benchmarks/raw_requests.jsonl').readline())
arr = r['token_arrival_offsets_s']
itl = [(b-a)*1000 for a,b in zip(arr,arr[1:])]
print('TTFT ms', r['ttft_s']*1000)
print('mean ITL ms', statistics.fmean(itl))
print('E2E ms', r['e2e_s']*1000)
PY
```

## 12. 生成最终产物

Renderer 用原始 processed artifacts 重建 rows、raw consolidation 和 figures：

```bash
python scripts/render_m5_reports.py
../.venv-vllm/bin/python scripts/write_m5_parquet.py
```

第二条命令使用 vLLM venv，因为那里已有 PyArrow；第一条使用 root Python 的 Matplotlib。

验收 Parquet：

```bash
../.venv-vllm/bin/python - <<'PY'
import pyarrow.parquet as pq
t = pq.read_table('benchmarks/results.parquet')
print(t.num_rows, t.num_columns)
print(sorted(set(t['experiment_id'].to_pylist())))
print(t.schema.metadata)
PY
```

预期 136 rows、52 columns，覆盖 E1–E8、M3、W5；metadata 包含 formal commit。

## 13. Grafana 与离线报告的区别

Grafana 展示当前正在运行的 Router/Backend 状态；Parquet 展示已经结束的可复现实验。Grafana
不能替代请求级结果，因为 Prometheus rate 会受 scrape interval 和 dashboard time window 影响。

导入步骤见 `dashboards/grafana/README.md`。最先观察：

- Policy Version 是否与训练 step 同步增加；
- Prefix Cache Resets 是否每次 update 增加；
- Queue Depth 是否出现单 Replica 热点；
- Prefix hit 提升时 KV Usage/Errors 是否恶化。

## 14. 如何写诚实结论

推荐句式：

```text
在 [机器/模型/工作负载/重复次数] 下，variant 相对 baseline 的 [指标]
由 A 变为 B；同时 [另一个指标] 由 C 变为 D。该结果支持 X，不能外推到 Y。
```

避免：

- “FP8 无损”——文本只有 68.75% 与 BF16 相同；
- “Prefix Affinity 更快”——它提高 hit，但吞吐略降且 2:1 热点；
- “Chunking 加速长上下文”——2K budget 本轮更慢；
- “GRPO 收敛”——只有 4 Split steps 且 reward 回落。

## 15. 常见失败

### Artifact commit mismatch

不要直接覆盖。先把旧目录移动到 `/tmp` 或明确的 archive，再在新 commit 运行。这样两个版本
的结果不会被一个 JSON 拼在一起。

### 端口已占用

```bash
ss -ltnp | rg ':826[0-4]'
```

只终止属于本轮的 PID。不要全局 `pkill vllm`。

### Matplotlib 有，但 PyArrow 没有

按上面分别使用 root Python 与 `.venv-vllm`。不要为一个 renderer 随意改动已验证 runtime。

### 图很好看但 source 丢失

打开 `m5_consolidated_rows.json`，确认每行 `source_artifact` 存在；Renderer 对缺组、commit 和
request failures 都有断言。

## 16. 实验记录模板

```text
experiment_id:
question:
baseline / variant:
controlled variables:
warmup shape / count:
repetitions:
request count:
git commit:
raw JSONL:
failed requests:
primary metric:
secondary tradeoff:
unexpected result:
claim boundary:
```

## 17. 练习

1. 从 raw JSONL 独立重算 E3 2K/并发 8 的 p95 TTFT。
2. 比较 mean 与 median vLLM E1 throughput，解释 std 较大的原因。
3. 给 E4 设计一个能把 32/16 热点压回 28/20 的 queue weight 实验。
4. 设计一个真正的 offline KV scale calibration 数据集，不使用当前 synthetic repeated tokens。
5. 为 W5 加 Poisson arrival，但保持 request mix 和 seed 可复现。
