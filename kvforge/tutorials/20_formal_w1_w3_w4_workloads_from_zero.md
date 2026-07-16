# 从零设计、运行并读懂 W1/W3/W4 正式 Workload

本章对应 `RL_VLLM.md` 的 G14、G15、G16。读完后，即使你从未做过 LLM serving benchmark，
也应该能解释并复现：

- W1 为什么同时扫描输入长度和并发；
- W3 怎样精确构造共享前缀比例；
- Prefix Cache 命中与 Prefix-Affinity 路由有什么区别；
- W4 的 `num_generations` 为什么应该使用服务端原生 `n`；
- warmup、重复实验、请求级 raw 和聚合统计怎样互相追溯；
- 怎样识别“缓存开了但没有真正命中”或“吞吐提高但尾延迟恶化”。

---

## 0. 学完后的验收目标

你应该能够：

1. 区分 input token、output token、request 和 rollout；
2. 解释 concurrency 与 requests 数量的区别；
3. 说明 TTFT、ITL、E2E、throughput、goodput；
4. 手工算出一个 W3 单元应有多少共享请求；
5. 解释为什么 DP replica 的 KV Cache 默认互不共享；
6. 解释 Round-Robin 怎样破坏前缀局部性；
7. 解释 Prefix-Affinity 的 owner 是什么；
8. 区分 token cache hit 与 owner route hit；
9. 区分客户端复制请求与服务端原生 `n`；
10. 运行 W1、W3、W4 小范围调试；
11. 运行正式 3 次重复矩阵；
12. 从 artifact 定位任意一个 raw summary、JSONL 和 Parquet；
13. 读懂 mean、standard deviation 和 CI95；
14. 识别冷启动波动并诚实保留；
15. 说清本实验可以和不可以证明什么。

## 1. 固定工作目录

所有命令从项目目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
pwd
```

预期：

```text
/home/wenlong/llmads/infra-formyself/kvforge
```

本机 shell 可能带有 ADS 的动态库路径。为了避免 Python、Git 或 NVIDIA 工具加载错误版本的
OpenSSL/C++ 库，命令统一写成：

```bash
env -u LD_LIBRARY_PATH <command>
```

它只影响当前命令，不会永久修改环境。

## 2. 先认识一次 LLM 请求

一个最简单的生成请求包含：

```text
prompt/input tokens -> 模型 prefill -> 第一个 output token -> 后续 decode tokens
```

两个阶段：

- Prefill：一次处理整个输入，长 prompt 对它影响大；
- Decode：一次通常产生一个 token，输出长度和并发对它影响大。

因此 W1 不能只测一种输入长度。128-token 输入代表短交互；512-token 输入能观察 prefill 增大后
吞吐和 TTFT 是否变化。

## 3. 五个最常用指标

### 3.1 TTFT

Time To First Token：请求发出到第一个 token 到达。

```text
TTFT = first_token_arrival - request_start
```

它包含排队、prefill 和首 token 计算。

### 3.2 ITL

Inter-Token Latency：相邻输出 token 的到达间隔。一个请求有多个 ITL 样本。

### 3.3 E2E

End To End latency：整个请求结束时间减开始时间。

### 3.4 Throughput

常用口径：

```text
requests/s
input tokens/s
output tokens/s
total tokens/s
rollouts/s
```

不要把 requests/s 与 output tokens/s 混写。若两个实验 output length 不同，仅比较 requests/s
可能误导。

### 3.5 Goodput

满足 SLO 的成功请求吞吐。例如：

```text
成功 + TTFT <= 阈值 + ITL <= 阈值 + E2E <= 阈值
```

总 throughput 很高但大部分请求违反尾延迟 SLO 时，goodput 会明显较低。

## 4. 为什么同时看 P50、P95、P99

P50 是中位请求；P95/P99 描述尾部。假设 100 个请求中 99 个很快、1 个卡住，平均值可能仍然
漂亮，但 P99 会暴露异常。

KVForge 的 request JSONL 保存原始时间，summary 再计算分位数。你可以从 summary 往回找到
raw，而不是只相信一张表。

## 5. W1 的正式定义

G14 固定：

```text
input lengths = [128, 512]
output length = 128
prefix sharing = 0
concurrency = [1, 4, 16]
repeats = 3
warmup requests per cell = 4
seed = 20260716
temperature = 0
top_p = 1
```

总单元：

```text
2 input lengths × 3 concurrency × 3 repeats = 18
```

正式共 384 个 measured requests，失败为 0。

## 6. Concurrency 不是 Requests

假设 `concurrency=4`、`requests=32`：

- 最多同时飞行 4 个请求；
- 前 4 个完成后，新的请求继续进入；
- 总计仍然完成 32 个。

Concurrency 决定服务同时承受的压力，requests 决定样本量和测量时长。

## 7. 读 W1 配置

打开：

```bash
sed -n '1,220p' configs/serve/qwen_g14_w1.yaml
```

重点字段：

```text
model.path                 本地模型 snapshot
model.max_model_len        服务允许的最大序列长度
serve.cuda_devices         使用哪张 GPU
serve.enable_prefix_caching
benchmark.output_len
benchmark.seed
benchmark.temperature
benchmark.top_p
```

正式 runner 会覆盖每个 cell 的 input/concurrency，但不改变固定模型和采样规则。

## 8. 运行 W1

先确认没有其他 vLLM 占用端口/GPU：

```bash
env -u LD_LIBRARY_PATH nvidia-smi
ss -ltnp | rg '8100|8101|8200|8201' || true
```

运行 W1 组：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups w1 --repeats 3
```

正式 runner 要求 Git 工作区干净，因为 artifact 必须绑定唯一 commit。如果只是修改代码后的本地
调试，请先运行单元测试；不要通过删除 dirty 检查来伪造正式结果。

成功末尾：

```text
completed formal w1: pass=True failures=[]
```

## 9. 读 W1 artifact

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g14_w1_matrix.json").read_text())
print("commit", d["implementation_commit"])
print("pass", d["pass"])
print("records", len(d["records"]))
for row in d["aggregates"]:
    stats = row["statistics"]
    print(
        row["input_len"],
        row["concurrency"],
        round(stats["output_tokens_per_s"]["mean"], 2),
        round(stats["p95_ttft_ms"]["mean"], 2),
    )
PY
```

正式结果中，128-token/concurrency 16 的 output throughput 为 2,420.43 token/s；512-token/
concurrency 16 为 2,354.51 token/s，后者 P95 TTFT 为 41.89 ms。结论是吞吐随并发提升，但长
输入的尾 TTFT 有代价。

## 10. W3 为什么重要

真实应用常有大段重复内容：

- 相同 system prompt；
- 相同工具说明；
- 同一个 RAG 文档；
- 同一问题生成多个候选答案。

若重复前缀的 KV 仍在 cache 中，后续请求可以跳过部分 prefill。

W3 固定矩阵：

```text
prefix = [2048, 8192, 16384]
suffix = [128, 512]
sharing = [0.25, 0.50, 0.75, 1.00]
variants = [prefix_off, prefix_on, dp_round_robin, dp_prefix_affinity]
repeats = 3
```

共：

```text
3 × 2 × 4 × 4 × 3 = 288 records
```

## 11. “25% 共享”到底是什么意思

正式每个 cell 使用 8 个请求：

```text
25% -> 2 个请求共享同一 prefix identity
50% -> 4 个
75% -> 6 个
100% -> 8 个
```

其余请求仍保持相同长度，但 token 内容和 prefix identity 不同。这避免把长度差误当成缓存收益。

构造器在：

```text
kvforge/benchmark/workloads.py::build_shared_ratio_workload
```

单元测试验证请求数和共享比例是精确的，不依赖随机抽样碰巧接近目标。

## 12. Prefix Cache 命中的 token 边界

即使两个请求的前 2,048 token 相同，hit rate 也不会简单等于 2,048 / 总 token：

- vLLM 按 block 管理 KV；
- 最后一个 token 常需要重新计算才能得到 logits；
- suffix 是新内容；
- 第一个共享请求必须先填充 cache；
- warmup 后正式 runner 会 reset，避免把上一 cell 的 cache 带进来。

因此应读 vLLM 的真实 prefix query/hit counter，而不是根据长度手算一个“理想命中率”替代实测。

## 13. 为什么 Round-Robin 会丢失局部性

两个 DP replica 的内存是独立的：

```text
Replica 0: KV cache A
Replica 1: KV cache B
```

Round-Robin：

```text
request 1, prefix X -> replica 0
request 2, prefix X -> replica 1
```

第二个请求虽然与第一个共享 prefix X，但 replica 1 没有 replica 0 的 KV。

在 25% 共享、总请求 8 时恰好只有两个共享请求，所以 Round-Robin 的 cache hit 为 0。

## 14. Prefix-Affinity 的 owner

路由器以 policy version、cache salt、prefix identity 为键选择 owner：

```text
(policy_version, cache_salt, prefix_identity) -> replica
```

同一个有效前缀尽量回到同一个 replica。正式结果中 2K/128/25%：

```text
Round-Robin cache hit = 0
Prefix-Affinity cache hit = 0.118
Prefix-Affinity owner hit = 0.125
```

owner hit 是“请求是否被送回拥有该前缀的副本”，token hit 是“实际多少查询 token 命中 KV”。
两者单位不同，不能直接要求数值相等。

## 15. 运行 W3

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups w3 --repeats 3
```

W3 会启动四套配置，耗时明显长于 W1。不要同时再启动另一套正式 runner，否则 GPU、端口、
编译 cache 和 raw 路径都会互相干扰。

成功：

```text
completed formal w3: pass=True failures=[]
```

## 16. 读 W3 汇总与路由 raw

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g15_w3_matrix.json").read_text())
print(d["comparison"])
for row in d["aggregates"]:
    if (
        row["prefix_len"] == 2048
        and row["suffix_len"] == 128
        and row["sharing_ratio"] in {0.25, 1.0}
    ):
        stats = row["statistics"]
        print(
            row["variant"],
            row["sharing_ratio"],
            stats["prompt_cache_hit_rate"]["mean"],
            stats["prefix_owner_hit_rate"]["mean"],
        )
PY
```

查看一个 router decision：

```bash
sed -n '1,3p' benchmarks/raw/g14_g19/g15_prefix_affinity_routes.jsonl
```

应看到 prefix identity、选择的 backend、policy/cache 信息和 route reason，而不是只有最终命中率。

## 17. W4 与 GRPO 的关系

GRPO 对同一 prompt 生成多个候选，再根据组内 reward 计算 advantage。若每个 prompt 需要 16 个
候选，rollout engine 应有效处理同 prompt 多生成。

OpenAI-compatible completions 的原生字段：

```json
{
  "n": 16
}
```

服务端共享 prompt prefill、统一调度 16 个 sequence。若客户端简单发 16 个独立 HTTP 请求，
测试的是另一种排队行为，不是原生 `n`。

## 18. Request Group 与 Logical Rollout

一次 `n=16` HTTP 请求：

```text
1 request group
16 choices
16 logical rollouts
```

所以：

```text
rollouts_per_s = total choices / wall time
request_groups_per_s = HTTP groups / wall time
```

两者可能相差 16 倍。报告必须写清单位。

## 19. W4 保存哪些时间

`GenerationGroupRecord` 保存：

- group TTFT；
- 每个 choice 的 TTFT；
- 每个 choice 的 token arrival offsets；
- group E2E；
- 每个输出文本；
- prompt/completion token；
- cache hit；
- 请求状态。

这使得你可以检查“组很快完成”是否掩盖某个 choice 很慢。

## 20. 运行 W4

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups w4 --repeats 3
```

成功：

```text
completed formal w4: pass=True failures=[]
```

## 21. 读 W4 artifact

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g16_w4_matrix.json").read_text())
print(d["comparison"])
for row in d["aggregates"]:
    s = row["statistics"]
    print(
        row["variant"],
        "n=", row["num_generations"],
        "rollout/s=", round(s["rollouts_per_s"]["mean"], 3),
        "std=", round(s["rollouts_per_s"]["std_population"], 3),
        "cache=", round(s["prompt_cache_hit_rate"]["mean"], 3),
    )
PY
```

正式 Prefix On 的 `n=2` 三轮约为 1.65/2.43/2.41 rollout/s。不要删除第一轮；它是冷态或系统
扰动的一部分，正是多次重复和标准差存在的原因。

## 22. 怎样从 aggregate 回到 raw

以 W1 128-token/concurrency 1/repeat 1 为例：

```bash
find benchmarks/raw/g14_g19/47f83185d701/g14/in128-c1-r1 \
  -maxdepth 1 -type f -printf '%f\n' | sort
```

应包括：

```text
*-requests.jsonl
*-requests.parquet
*-nvml.jsonl
*-prometheus.jsonl
*-summary.json
```

用 run id 连接它们。summary 是聚合，不应反过来手工编造 raw。

## 23. Mean、Std、CI95 怎么读

三次值 `x1,x2,x3`：

```text
mean = (x1+x2+x3)/3
population std = sqrt(sum((xi-mean)^2)/3)
CI95 half width = 1.96 * sample_std / sqrt(3)
```

本项目 artifact 同时保存 n、mean、population std、CI95 half-width、min、max。只有三次重复时
CI 仍较宽，不要把它当成无限样本的精确真值。

## 24. 常见失败：端口被占用

症状：health timeout、日志出现 address already in use。

检查：

```bash
ss -ltnp | rg '8100|8101|8200|8201'
ps -ef | rg 'vllm|kvforge' | rg -v rg
```

先确认进程是否属于你当前任务。不要盲目 `kill -9` 其他用户或其他实验。

## 25. 常见失败：GPU 上已有模型

```bash
env -u LD_LIBRARY_PATH nvidia-smi
```

若显存已被占用，正式矩阵的启动时间、可用 KV blocks 和吞吐都不可比。停止属于本任务的旧服务，
再次确认 GPU 空闲后重跑。

## 26. 常见失败：前缀命中始终为 0

按顺序检查：

1. 配置是否 `enable_prefix_caching: true`；
2. 两个请求的 token ids 是否真的相同；
3. policy version/cache salt 是否相同；
4. DP 请求是否落到同一 replica；
5. 第一个共享请求是否先完成 cache seeding；
6. 是否在测量开始前错误执行了 reset；
7. Prometheus prefix counter source 是否存在。

不要先改统计公式；先验证请求和服务端真实 cache 状态。

## 27. 常见失败：Parquet 写入错误

确认 benchmark 依赖：

```bash
python - <<'PY'
import pyarrow
print(pyarrow.__version__)
PY
```

缺少时在当前控制环境安装项目 benchmark extras；不要在正在运行的 vLLM 服务进程内热修改依赖。

## 28. 常见失败：工作区 dirty

正式 runner 会拒绝：

```text
formal G14-G19 runs require a clean implementation commit
```

这不是多余限制。若代码改了但 artifact 仍写旧 commit，结果无法复现。先检查：

```bash
git status --short
git diff
```

确认变更、运行测试并按项目流程提交后，再做正式实验。不要临时注释 dirty gate。

## 29. 实验记录模板

复制到你的实验笔记：

```text
日期：
Git commit：
分支：
主机/GPU：
模型 snapshot：
vLLM 版本：
运行组：w1 / w3 / w4
配置文件：
seed/temperature/top_p：
warmup 数：
重复数：
artifact：
raw root：
请求数/失败数：
核心均值/std/CI95：
异常值：
异常是否保留：
可以证明：
不能证明：
```

## 30. 小练习

1. W3 每格 8 个请求，75% 共享时有几个共享请求？
2. 为什么 Round-Robin 的 25% 共享命中会为 0？
3. 为什么 Prefix-Affinity owner hit 不是 token hit？
4. `n=16` 的一个 HTTP request 是多少 request group、多少 logical rollout？
5. W1 并发从 1 到 16 后吞吐上升，为什么不能说延迟也改善？
6. 找到 G16 Prefix On `n=2` 第一轮 raw summary，确认异常值仍存在。
7. 从 G15 route JSONL 找到一个 prefix owner hit，并解释选择原因。

## 31. 本章验收问题

如果你能不用看答案解释下面问题，本章就通过：

- Prefill 和 decode 分别主要受什么影响？
- P95 TTFT 与 output tokens/s 为什么必须同时看？
- W3 怎样保证非共享请求的长度仍相同？
- DP replica 为什么默认不能互相命中 KV？
- Policy version 和 cache salt 为什么属于 prefix identity？
- 原生 `n` 与客户端 fan-out 的调度语义有什么差别？
- 为什么正式结果必须绑定 clean commit？

## 32. 对应代码、测试和证据

实现：

- `kvforge/benchmark/workloads.py`
- `kvforge/benchmark/runner.py`
- `kvforge/benchmark/grpo_workload.py`
- `kvforge/benchmark/metrics.py`
- `scripts/run_g14_g19_matrix.py`

测试：

- `tests/unit/test_workloads.py`
- `tests/unit/test_formal_observability.py`
- `tests/unit/test_prometheus_parser.py`

正式证据：

- `artifacts/g14_w1_matrix.json`
- `artifacts/g15_w3_matrix.json`
- `artifacts/g16_w4_matrix.json`
- `benchmarks/raw/g14_g19/47f83185d701/`
- `reports/g14_g19_formal_workloads_quality_observability_report.md`

下一章会把 FP8 KV 的容量收益与质量风险拆开，建立不能被吞吐提升绕过的生产质量门。
