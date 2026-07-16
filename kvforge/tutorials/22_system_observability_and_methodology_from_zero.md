# 从零建立 vLLM 系统观测、精确重算指标与可复现实验方法学

本章对应 `RL_VLLM.md` 的 G18 和 G19。目标是回答两个问题：

1. 服务变慢或 OOM 时，GPU、显存、KV、调度器到底发生了什么？
2. 这次实验能否被另一个人从同一 commit 和输入复现？

本章从 counter/gauge 等基础概念讲起，再解释一次真实失败：vLLM 能报告抢占，却没有公开精确
重算 token。KVForge 通过官方 stat-logger plugin 暴露调度器已有数据，并用三轮压力实验证明
恒等式。

---

## 0. 学完后的能力清单

1. 区分日志、时序 metric、请求 raw 和聚合 artifact；
2. 区分 Prometheus counter、gauge、histogram；
3. 正确对 counter 做 before/after delta；
4. 解释 GPU utilization 与 SM occupancy 的边界；
5. 解释 HBM used 与 memory-controller activity；
6. 区分 modeled bytes/s 与 NVML activity percent；
7. 解释 KV usage、preemption、recompute、eviction；
8. 推导 `recomputed = preempted_queries - preempted_hits`；
9. 理解 vLLM stat logger entry point；
10. 安装并验证 KVForge metric plugin；
11. 运行 G18 压力实验；
12. 从 Prometheus raw 验证精确 counter；
13. 区分 public preemption count 与 repeated re-admission；
14. 解释单实例 serving 为什么没有 NCCL traffic；
15. 生成并检查 G19 provenance manifest；
16. 理解为什么正式 runner 要求 clean Git；
17. 识别 bare-metal 与 container image 证据；
18. 保存失败实验而不是只留绿色结果。

## 1. 固定工作目录

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
pwd
```

后续命令用：

```bash
env -u LD_LIBRARY_PATH <command>
```

避免本机 ADS 动态库污染系统 Python 和 NVIDIA 工具。

## 2. 四类证据不要混在一起

### 2.1 Server log

回答：服务启动参数、warning、exception、worker 生命周期是什么？

### 2.2 Request raw

回答：每个请求何时开始、首 token、每个 token、结束、状态和 token 数是什么？

### 2.3 Time-series metrics

回答：请求窗口内 GPU/KV/queue/power 等怎样随时间变化？

### 2.4 Aggregate artifact

回答：多次重复的 mean/std/CI95、门禁和 provenance 是什么？

aggregate 不能替代 raw；server log 也不能证明每个请求成功。

## 3. Prometheus Counter

Counter 只增不减，例如：

```text
vllm:prompt_tokens_total
vllm:num_preemptions_total
kvforge:recomputed_tokens_total
```

一个实验窗口的值：

```text
delta = after - before
```

不能直接把 `after` 当成本轮，因为服务启动以来可能已经做过 warmup。

若 counter 在同一进程内下降，通常意味着服务重启、采样到了不同 replica、metric reset 或 label
聚合错误。正式 `system_metric_delta()` 遇到负值会报错，不悄悄取绝对值。

## 4. Prometheus Gauge

Gauge 可升可降，例如：

```text
vllm:kv_cache_usage_perc
vllm:num_requests_running
vllm:num_requests_waiting
```

它不做 before/after delta。时序中通常读 peak、mean 或特定时点。

## 5. Prometheus Histogram

Histogram 常有：

```text
*_bucket
*_count
*_sum
```

G18 的 KV block idle-before-evict：

```text
mean idle seconds = delta(sum) / delta(count)
```

若 count=0，mean 应为 `null`，不能除以零或写成 0 秒。

## 6. 多 Label 为什么要聚合

DP/TP 可能导出：

```text
metric{engine="0"} 100
metric{engine="1"} 50
```

Counter 总量要按 engine 求和。Gauge 是否求和要看语义；两个 engine 的 KV usage ratio 相加可能
超过 1，所以应明确是 per-engine peak、sum 还是 selected source。

KVForge parser 对正式 metric 维护显式 alias 和 source 字段，缺失时返回 `source=null`，不会伪造
一个数字。

## 7. GPU Utilization 到底是什么

NVML `utilization.gpu` 表示采样窗口内有一个或多个 kernel 执行的时间比例。它不是：

- SM occupancy；
- tensor core utilization；
- FLOP/s 占峰值比例。

本机没有 DCGM，因此报告把它明确写成：

```text
SM-active interval proxy; DCGM unavailable
```

这比把 40% NVML util 写成“SM occupancy 40%”更诚实。

## 8. HBM/GDDR Usage

NVML memory info：

```text
used bytes
total bytes
used / total
```

它回答容量，不回答带宽。一张卡用了 4.24 GiB，不代表每秒读写 4.24 GiB。

## 9. Memory-Controller Activity 与 Bytes/s

NVML `utilization.memory` 是 memory controller 活跃时间百分比。它没有直接告诉你传输了多少 bytes。

G18 同时报：

```text
controller activity percent
vLLM modeled read bytes
vLLM modeled write bytes
modeled total GB/s = (read+write)/wall_time
```

前者是真实硬件活动 proxy；后者是按 vLLM performance model 估算的字节流量。两者来源不同，
不能合并成一个“实测 HBM GB/s”。

## 10. Power 与 Temperature

NVML 采样：

```text
power watts mean/peak
temperature C mean/peak
```

短实验温度可能受前一个实验影响；因此正式顺序、warmup 和三次重复必须保留，不能只截一个最低温
的样本。

## 11. KV Cache Usage

Gauge：

```text
vllm:kv_cache_usage_perc
```

G18 刻意把 `gpu_memory_utilization` 设为 0.03，使 KV 容量很小，再使用长输入、高并发和长输出把
usage 推到接近 1，触发抢占和淘汰。这不是推荐生产配置，而是 fault-pressure experiment。

## 12. 什么是 Preemption

当 KV blocks 不足，调度器可能暂停一个正在运行的 request，释放其 blocks，让其他请求继续。
之后该请求重新进入调度。如果部分 KV 仍可由 prefix cache 找回，只需重算缺失部分；如果没有
幸存 KV，则需要重算更多 token。

## 13. 第一次失败：为什么公开 Prompt Counter 得到 0

旧实现假设：

```text
recomputed ≈ prompt_tokens_total delta - original prompt tokens
```

第一次三轮压力均观察到：

```text
preemption = 1
prompt delta = 16 × 7168 = 114688
estimated recompute = 0
```

这说明 vLLM 0.25.1 的公开 prompt counter 没有重复计入被抢占后的 replay prefill。继续用该公式会
把真实重算报告为 0。

失败证据：

```text
artifacts/g18_recomputed_metric_gap_failure.json
benchmarks/raw/g14_g19/20b1b1486010/g18/
```

## 14. vLLM 内部已有精确数据

源码中的 `PrefixCacheStats` 保存：

```text
preempted_requests
preempted_queries
preempted_hits
```

被抢占请求重新准入时：

```text
queries = 本次需要考虑的全部历史 token
hits = 从仍存活 KV blocks 找回的 token
queries - hits = 本次实际需要重新计算的 token
```

多次抢占会多次累加，因此覆盖真实调度行为。

## 15. 为什么不修改 Site-Packages

直接改虚拟环境里的 vLLM 源码会造成 Git 不跟踪、换机器消失、pip reinstall 覆盖、其他人不知道
runtime 被 patch。vLLM 提供官方 entry point：

```text
vllm.stat_logger_plugins
```

KVForge 用它注册插件，不改第三方安装目录。

## 16. Plugin 结构

`pyproject.toml`：

```toml
[project.entry-points."vllm.stat_logger_plugins"]
kvforge_preemption_recompute = "kvforge.integrations.vllm_recompute_metrics:PreemptionRecomputeStatLogger"
```

实现：

```text
kvforge/integrations/vllm_recompute_metrics.py
kvforge/observability/recompute.py
```

导出：

```text
kvforge:preempted_requests_total
kvforge:preempted_query_tokens_total
kvforge:preempted_hit_tokens_total
kvforge:recomputed_tokens_total
```

## 17. 安装 Entry Point

editable install 让 vLLM 环境的 package metadata 发现 entry point：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip install \
  --no-deps -e .
```

`--no-deps` 防止为了刷新本项目 metadata 而意外升级 vLLM/torch。

验证：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
from importlib.metadata import entry_points

items = list(entry_points(group="vllm.stat_logger_plugins"))
for item in items:
    print(item.name, "->", item.value)
assert any(item.name == "kvforge_preemption_recompute" for item in items)
PY
```

## 18. 单元测试精确恒等式

```bash
env -u LD_LIBRARY_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_vllm_recompute_plugin.py \
  tests/unit/test_prometheus_parser.py \
  tests/unit/test_formal_observability.py
```

测试覆盖 scheduler stats 到 counter、多 label 解析、before/after delta、`queries >= hits`、
`recomputed = queries - hits` 和 G18 summary 信号完整。

## 19. G18 压力配置

```bash
sed -n '1,240p' configs/serve/qwen_g18_pressure.yaml
```

关键条件：

```text
input = 7168
output = 1024
requests = 16
concurrency = 16
gpu_memory_utilization = 0.03
kv_cache_metrics_sample = 1.0
repeats = 3
warmup requests = 2
```

`sample=1.0` 表示淘汰事件全部采样。生产中可能降低采样率以减少开销，但正式 G18 需要完整证据。

## 20. 运行 G18

先确认插件和 GPU：

```bash
env -u LD_LIBRARY_PATH nvidia-smi
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -c \
  "from importlib.metadata import entry_points; print(list(entry_points(group='vllm.stat_logger_plugins')))"
```

正式运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups pressure --repeats 3
```

预期每轮打印非零 recompute：

```text
G18 r=1: preempt=1 recomputed=247185 ...
G18 r=2: preempt=1 recomputed=247185 ...
G18 r=3: preempt=1 recomputed=247185 ...
completed formal pressure: pass=True failures=[]
```

## 21. 读取 G18 Summary

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g18_system_observability.json").read_text())
print("pass", d["pass"])
for row in d["records"]:
    s = row["summary"]["system_metrics"]
    print(
        "repeat", row["repetition"],
        "preemption", s["preemption_count"],
        "re-admit", s["preempted_requests_observed"],
        "queries", s["preempted_query_tokens"],
        "hits", s["preempted_hit_tokens"],
        "recompute", s["recomputed_tokens"],
        "source", s["recomputed_tokens_source"],
    )
PY
```

三轮恒定：

```text
queries = 1,447,457
hits = 1,200,272
recompute = 247,185
```

手算：`1,447,457 - 1,200,272 = 247,185`。

## 22. Public Preemption=1，为什么 Re-admit=181

两个 metric 不是同一口径：

- vLLM public counter 在当前版本/汇总路径显示一次抢占事件计数；
- 插件的 preempted requests 来自 previously-preempted request 每次重新准入；
- 压力极高时，一个请求可反复抢占和重入。

因此 181 不是“181 个独立 HTTP 请求”；正式总请求仍是 16。

## 23. 从 Raw Prometheus 直接验证

```bash
find benchmarks/raw/g14_g19/47f83185d701/g18/pressure-r1 \
  -name '*prometheus.jsonl' -print
```

查看首尾：

```bash
FILE=$(find benchmarks/raw/g14_g19/47f83185d701/g18/pressure-r1 \
  -name '*prometheus.jsonl' | head -n 1)
sed -n '1p' "$FILE"
tail -n 1 "$FILE"
```

这些是 request-aligned snapshots。summary 还保存 before/after counter delta 和具体 source。

## 24. KV Idle-Before-Evict

三轮 sample count：1,374、8,361、8,361；mean idle seconds 约 7.913、12.968、13.477。

它描述 block 在淘汰前空闲多久。低值可能意味着强烈容量压力，刚空闲就被回收；高值可能意味着
缓存保存较久。解释必须结合 workload、usage peak 和 hit rate。

## 25. G18 其他正式值

| 轮次 | GPU util mean | Memory controller mean | Modeled total GB/s | HBM peak | Power mean | Temp peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40.22% | 27.14% | 363.60 | 4.24 GiB | 221.0 W | 59°C |
| 2 | 36.71% | 24.74% | 326.63 | 4.24 GiB | 211.2 W | 54°C |
| 3 | 41.96% | 28.09% | 366.68 | 4.24 GiB | 225.0 W | 55°C |

Modeled GB/s 不能标成硬件计数器实测带宽；报告已明确 source。

## 26. NCCL Bandwidth 为什么来自 M0

G18 pressure 是单进程、单 GPU serving，不做 TP collective，因此本轮没有 NCCL traffic。

正式 artifact 引用同机 M0：

```text
artifacts/nccl_bandwidth.json
all_reduce / all_gather / broadcast
max measured algorithmic/bus bandwidth = 26.46 GB/s
```

正确写法是 “NCCL not applicable to this single-process pressure run; independent same-host reference
attached”，不能写“本轮 NCCL=0，所以 NCCL 很慢”。

## 27. G19 要解决什么

性能数字受 code commit、模型 snapshot、配置、seed/sampling、torch/vLLM/CUDA、GPU、容器、warmup、
重复次数和未提交修改影响。G19 把这些放入 machine-readable manifest，并验证 G14–G18 全部属于
同一 commit。

## 28. 为什么 Formal Run 必须 Clean Git

假设 HEAD 是 A，但本地改了代码 B，artifact 只写 HEAD=A。其他人 checkout A 得不到 B，结果不可
复现。因此 runner 开始时检查 `git dirty == false`。

正式执行后 raw/artifact 变 dirty 是预期；关键是实验开始时实现必须已提交。

## 29. Container 与 Bare Metal

若在容器中，记录 image/digest。若不在容器，不能留空让读者猜，而应显式写：

```text
NONE_BARE_METAL_HOST
```

当前正式 artifact 使用这个值。这不是容器复现，但清楚说明运行边界。

## 30. Dependency Provenance

G19 分开记录：

- 控制脚本环境的 Python/依赖；
- vLLM runtime 的 Python、vLLM、torch、transformers；
- CUDA runtime；
- `artifacts/environment.lock` 路径和 SHA256。

控制环境可能没有 vLLM，不能看到顶层 `vllm=null` 就误判服务没用 vLLM；应看独立
`vllm_runtime` 字段。

## 31. 运行 G19 Finalize

在同一 clean implementation commit 上先产生 G14–G18，再运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups finalize --repeats 3
```

若 artifact 属于不同 commit，finalize 会失败。最严格的一键方式：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py --repeats 3
```

## 32. 读取 G19

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g19_experiment_methodology.json").read_text())
print("pass", d["pass"])
for name, ok in d["method_checks"].items():
    print(name, ok)
for name, row in d["evidence"].items():
    print(name, row["implementation_commit"], row["pass"], row["sha256"])
PY
```

所有 method check 应为 `True`，G14–G18 commit 应相同。

## 33. Mean、Variance 与 CI95

G19 不只检查 `repeats>=3`，还要求 aggregate 写入：

```text
n
mean
std_population
ci95_half_width
min
max
```

只有三次时 CI95 仍不稳定，所以它是工程重复性边界，不是大样本统计保证。性能差异若小于噪声，
应增加重复次数，而不是只挑最好一次。

## 34. 常见失败：Plugin Entry Point 不存在

错误：

```text
the vLLM runtime does not have KVForge's recompute stat-logger entry point
```

修复并验证：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip install \
  --no-deps -e .
```

不要只设置 `PYTHONPATH`；entry point 属于 package metadata，必须让目标 vLLM Python 发现。

## 35. 常见失败：Recomputed 仍为 0

按顺序检查：

1. `/metrics` 是否有 `kvforge:recomputed_tokens_total`；
2. source 是否为该 metric；
3. pressure 是否真的产生 preemption；
4. KV usage peak 是否接近 1；
5. 是否错误使用 prompt delta 旧公式；
6. before snapshot 是否在压力前；
7. 服务是否重启导致 counter reset。

若没有 preemption，不能为了门禁通过手工写非零；应调整可解释的压力配置并重跑。

## 36. 常见失败：NVML 没有样本

检查 target GPU index、`CUDA_VISIBLE_DEVICES` 映射、pynvml import、采样任务启动时间、workload
长度和 NVIDIA driver。

```bash
env -u LD_LIBRARY_PATH python - <<'PY'
import pynvml
pynvml.nvmlInit()
print(pynvml.nvmlDeviceGetCount())
PY
```

若 provenance 的 distribution 名显示 `pynvml=null`，但模块由 `nvidia-ml-py` 提供，应以 import 和
raw 样本为准，同时改进 distribution-name 映射，不能删除 NVML 门禁。

## 37. 常见失败：Counter 下降

不要 `max(0, after-before)` 掩盖。检查 server PID、run id、endpoint 和 replica labels。正式代码只
在 delta 非负时继续；counter reset 必须建立新窗口。

## 38. 常见失败：正式结果属于旧 Commit

G19 报 `Gxx belongs to another commit`，说明修复后只重跑了部分 group。正确做法是让 G14–G18
全部在新 commit 上重跑，再 finalize。不能手工替换 JSON 中的 commit。

## 39. 为什么保留失败 Artifact

失败记录能回答哪个公式曾错误、当时真实 counter 是什么、修复为何必要、最终是否只通过了换口径。
G18 失败 artifact 明确写 `accepted_as_pass=false`，并指向三轮 raw。最终成功没有覆盖历史。

## 40. 实验记录模板

```text
日期：
Git commit/branch/dirty-at-start：
主机/GPU：
container image 或 NONE_BARE_METAL_HOST：
控制 Python/依赖：
vLLM Python/vLLM/torch/CUDA：
模型/config/data SHA256：
warmup/repeats：
request count/failures：
NVML/Prometheus sample count/errors：
GPU util mean/peak：
HBM used/capacity：
memory controller activity：
modeled read/write bytes：
power/temp：
KV usage peak：
preemption：
preempted queries/hits：
recomputed identity：
eviction count/idle mean：
NCCL applicable：
raw root：
aggregate SHA256：
失败记录：
可以证明：
不能证明：
```

## 41. 小练习

1. Counter before=120、after=200，本轮 delta 是多少？Gauge 能否同样计算？
2. 为什么 NVML memory utilization 不能直接写成 GB/s？
3. 手算 `1,447,457 - 1,200,272`。
4. 为什么 16 个请求会有 181 次 preempted re-admission？
5. 从第一轮 raw summary 找出 recomputed source。
6. 从 Prometheus JSONL 找到 KV usage peak 附近的样本。
7. 解释为何 single-GPU pressure 的 NCCL 是 not applicable，而不是 measured zero。

## 42. 本章验收问题

- Counter、Gauge、Histogram 分别怎样聚合？
- GPU utilization 与 SM occupancy 有什么区别？
- HBM capacity 与 memory bandwidth 有什么区别？
- 旧 prompt-delta 重算公式为什么失败？
- stat logger plugin 为什么比修改 site-packages 可复现？
- `queries-hits` 为什么是准确重算 token？
- 为什么所有正式 artifact 必须属于同一 clean commit？
- bare metal 为什么也必须显式记录？
- 失败 artifact 对科学诚信有什么价值？

## 43. 对应代码、测试和证据

实现：

- `kvforge/observability/prometheus.py`
- `kvforge/observability/system_metrics.py`
- `kvforge/observability/recompute.py`
- `kvforge/integrations/vllm_recompute_metrics.py`
- `kvforge/benchmark/provenance.py`
- `scripts/run_g14_g19_matrix.py`
- `pyproject.toml`

测试：

- `tests/unit/test_vllm_recompute_plugin.py`
- `tests/unit/test_prometheus_parser.py`
- `tests/unit/test_formal_observability.py`
- `tests/unit/test_vllm_engine.py`

正式成功证据：

- `artifacts/g18_system_observability.json`
- `artifacts/g19_experiment_methodology.json`
- `benchmarks/raw/g14_g19/47f83185d701/g18/`

失败边界：

- `artifacts/g18_recomputed_metric_gap_failure.json`
- `benchmarks/raw/g14_g19/20b1b1486010/g18/`

综合报告：

- `reports/g14_g19_formal_workloads_quality_observability_report.md`

至此，G14–G19 的 workload、质量、系统指标和方法学形成完整证据链。下一阶段会把同样原则用于
G09 双卡分阶段 Colocate、G20 多模型容量边界和 G22 Policy Cache 故障注入。
