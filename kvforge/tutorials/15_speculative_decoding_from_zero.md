# 第 15 章：从零理解并实测 Speculative Decoding

本章对应 `RL_VLLM.md` 的 Speculative Decoding / E11，以及验收矩阵 G08。读者不需要提前
学过推测解码，但应先完成第 3 章，知道怎样启动 vLLM 服务、什么是 token、TTFT 和 ITL。

正式报告：`reports/g08_speculative_decoding_report.md`。

## 1. 学完本章后你能做什么

你将能够：

1. 用“draft 先猜、target 验证”的直观模型解释 speculative decoding；
2. 区分 draft token 数、接受率和每轮接受长度；
3. 在 KVForge YAML 中配置 target、draft 和 speculative tokens；
4. 从 engine log 证明 draft model 真的加载，而不是只相信配置文件；
5. 从 Prometheus 累计 counter 计算计量窗口内的接受率；
6. 公平比较普通 decode 与 Spec1/Spec3/Spec5；
7. 解释为什么接受率高仍可能更慢；
8. 用标准答案任务判断质量是否回退；
9. 识别 model runner 混杂变量并保留失败实验；
10. 从零复现 24 个 benchmark 单元并独立判断是否验收通过。

## 2. 先建立直觉：为什么需要“推测”

普通自回归生成每次只能确认下一个 token：

```text
已有 tokens -> target 算一次 -> token 1
已有 tokens + token 1 -> target 再算一次 -> token 2
已有 tokens + token 1 + token 2 -> target 再算一次 -> token 3
```

如果 target 很大，每一步都要读取大量模型权重。decode 阶段每次参与计算的 token 很少，GPU
可能主要等待显存把权重送到计算单元，而不是缺少算力。这叫 memory-bandwidth-bound。

Speculative decoding 增加一个更小、更快的 draft model：

```text
draft 连续猜 3 个：A, B, C
target 一次并行检查：A 对吗？B 对吗？C 对吗？
```

如果 A、B、C 都能接受，一次 target 调用就推进多个 token。若只接受 A，target 仍会给出正确
的下一个 token，生成继续进行。

可以把它想成：

- draft 是先做题的学生；
- target 是批改老师；
- 老师可以一次批改多道已写好的答案；
- 学生猜得准时，老师少做重复工作；
- 学生太慢或总猜错时，批改成本反而让整个流程更慢。

## 3. 三个核心量

### 3.1 Speculative token 数

本项目比较：

```text
Spec1: 每轮最多提出 1 个 draft token
Spec3: 每轮最多提出 3 个 draft tokens
Spec5: 每轮最多提出 5 个 draft tokens
```

token 数更大不等于更快。后部 token 依赖前部所有猜测，越靠后越容易因前面分歧而失效。

### 3.2 Token acceptance rate

假设 100 轮一共提出 300 个 draft tokens，target 接受 180 个：

```text
acceptance_rate = 180 / 300 = 60%
```

它回答“提出的候选里有多少被接受”。

### 3.3 Acceptance length

同一例子有 100 个 drafts、180 个 accepted tokens：

```text
acceptance_length = 1 + 180 / 100 = 2.8
```

前面的 `1` 表示每轮至少由 target 产生或确认一个 token。平均每轮推进 2.8 tokens，比普通
decode 的每轮 1 token 多，但是否更快还取决于 draft 和验证成本。

## 4. 为什么“接受率 78%”仍可能更慢

总时间可粗略写成：

```text
总时间 = draft 生成成本 + target 验证成本 + 调度/采样成本
       - 因一次推进多个 token 而节省的 target decode 成本
```

Speculative decoding 容易受益的情况：

- target 很大，单个 decode step 昂贵；
- draft 远小于 target；
- draft 与 target 同源，预测相似；
- 输出较长，有足够多 decode steps 摊薄固定开销；
- 中低 QPS 下，普通 continuous batching 不能充分摊薄 target 权重读取。

容易变慢的情况：

- target 本来就很小；
- 高并发已经让 continuous batching 很高效；
- draft 不够小；
- draft 接受率低；
- speculative tokens 太多，后部候选大量失效；
- 运行时为了 speculative 功能退回较慢的执行路径。

所以 G08 的通过条件是“完整、正确地测试并诚实报告”，不是“必须加速”。

## 5. 本章使用的模型

正式矩阵：

| 角色 | 模型 | 参数规模 | 固定 revision |
| --- | --- | ---: | --- |
| Target | Qwen2.5-1.5B-Instruct | 约 1.5B | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Draft | Qwen2.5-0.5B-Instruct | 约 0.5B | `7ae557604adf67be50417f59c2c2f167def9a775` |

同一模型家族通常有兼容 tokenizer/vocabulary，并且小模型的预测更可能接近大模型。正式 artifact
对 `config.json`、`tokenizer.json` 和 safetensors 记录大小及 SHA-256，防止路径名字相同但
内容变化。

检查本机路径：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge

python - <<'PY'
from pathlib import Path
from kvforge.runtime.config import load_runtime_config

for name in ("baseline", "spec1", "spec3", "spec5"):
    config = load_runtime_config(Path(f"configs/serve/qwen_g08_{name}.yaml"))
    print(name)
    print("  target:", config.model.path)
    print("  draft: ", config.serve.spec_model)
    print("  tokens:", config.serve.spec_tokens)
PY
```

若模型不存在，loader 会在启动 GPU 进程前报 `model directory does not exist`。下载到其他位置
后，应更新四份 G08 配置，不要建立一个名字正确、内容错误的空目录来绕过检查。

## 6. 四份配置逐项解释

先列出文件：

```bash
ls configs/serve/qwen_g08_*.yaml
```

### 6.1 Baseline

`configs/serve/qwen_g08_baseline.yaml` 不包含 draft 参数：

```yaml
model:
  path: /path/to/Qwen2.5-1.5B-Instruct/snapshot
  served_name: kvforge-qwen-g08
  dtype: bfloat16
  max_model_len: 512

serve:
  enforce_eager: true
  use_v2_model_runner: false
  enable_prefix_caching: false
```

它回答“同一 target 在不用 speculative decoding 时有多快”。

### 6.2 Spec1/3/5

以 Spec3 为例：

```yaml
serve:
  spec_method: draft_model
  spec_model: /path/to/Qwen2.5-0.5B-Instruct/snapshot
  spec_tokens: 3
```

KVForge 转成 vLLM CLI：

```text
--spec-method draft_model
--spec-model /path/to/draft
--spec-tokens 3
```

配置校验规则：

- `spec_tokens` 必须大于 0；
- `spec_model` 必须是现有目录；
- 有 model/method 时必须同时有 `spec_tokens`；
- 只有 `spec_tokens`、没有 model/method 会被拒绝。

运行单元测试验证：

```bash
python -m pytest \
  tests/unit/test_runtime_config.py \
  tests/unit/test_vllm_engine.py \
  tests/unit/test_speculative_metrics.py \
  tests/unit/test_speculative_decoding.py \
  tests/unit/test_speculative_quality.py -q
```

## 7. 为什么四种模式全部固定 V1 Model Runner

安装的 vLLM 0.25.1 默认可能让普通 Qwen 使用 V2 Model Runner，但 `draft_model` 尚不支持 V2，
会自动回退 V1。如果 baseline 使用 V2、speculative 使用 V1，比较同时改变两个变量。

G08 配置使用：

```yaml
use_v2_model_runner: false
```

KVForge 写入子进程环境：

```text
VLLM_USE_V2_MODEL_RUNNER=0
```

正式聚合器还会读取 engine log：

```bash
rg -n 'Using V2 Model Runner|gpu_model_runner.py' \
  benchmarks/raw/g08/*/engine.log
```

正式结果每个 variant 都应解析为：

```json
"model_runner": "V1"
```

配置意图和运行时事实必须同时存在。

## 8. 手动启动一个 Spec3 服务

开第一个终端：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python -m kvforge.cli.main serve \
  --config configs/serve/qwen_g08_spec3.yaml
```

这里删除 `LD_LIBRARY_PATH` 是因为本机 ADS 库路径会污染系统 OpenSSL/运行时库。看到健康服务后，
开第二个终端：

```bash
curl --noproxy '*' -s http://127.0.0.1:8272/health
```

检查 engine log 的实际配置：

```bash
rg -n 'speculative_config=|Loading drafter model|gpu_model_runner.py' \
  benchmarks/raw/g08/server_logs/qwen-g08-spec3-single.log
```

关键内容应包含：

```text
SpeculativeConfig(method='draft_model', model='...0.5B...', num_spec_tokens=3)
Loading drafter model...
```

如果只有 YAML 有 `spec_tokens: 3`，日志却没有以上内容，不能算成功。

停止服务：在第一个终端按 `Ctrl+C`。再检查：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

不要让手动服务占着 8272 端口后再启动正式矩阵。

## 9. 手动查看接受率 counter

服务仍运行时：

```bash
curl --noproxy '*' -s http://127.0.0.1:8272/metrics \
  | rg 'vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)'
```

这些是进程启动以来的累计值，不是单次请求值。正确测量方法：

```text
发 warmup
读取 before counters
发 measured requests
读取 after counters
delta = after - before
```

KVForge 的 `run_benchmark` 自动执行该顺序。若在 warmup 前读取 before，首次 kernel/JIT 请求的
counter 会混入计量窗口；若只读 after，就无法区分本轮和之前的请求。

解析器位于：

```text
kvforge/benchmark/speculative_metrics.py
```

它把 position label 转成：

```json
{
  "accepted_per_position": {"0": 783, "1": 612, "2": 504},
  "per_position_acceptance_rates": {
    "0": 0.671,
    "1": 0.524,
    "2": 0.432
  }
}
```

后部 position 接受率下降是正常且重要的信息。

## 10. 性能 workload 是怎样构造的

每个请求使用：

```text
input_len  = 128
output_len = 128
temperature = 0
min_tokens = max_tokens = 128
ignore_eos = true
```

固定输出长度的原因：如果一些 variant 提前遇到 EOS，只比较 token/s 会把“少生成”误当成
“更快”。逐请求 artifact 还检查 `completion_tokens == 128`。

并发 1：

```text
4 warmup + 8 measured，重复 3 次
```

并发 16：

```text
4 warmup + 32 measured，重复 3 次
```

四个 variant 的计量请求总数：

```text
4 × (3 × 8 + 3 × 32) = 480
```

warmup 总数：

```text
4 variants × 2 concurrencies × 3 repeats × 4 = 96
```

## 11. 为什么需要独立质量套件

长文本生成只要某一步选择不同 token，之后所有输入上下文都改变，完整后缀会分叉。全文
exact match 很敏感，不能单独回答“任务质量是否下降”。

G08 增加 16 个封闭式选择题：

- 简单算术；
- 数列和逻辑；
- 中英文常识；
- 二进制和 Python 基础；
- 每题有固定 A/B/C/D 标准答案；
- system message 要求只输出一个大写字母。

实现位于：

```text
kvforge/benchmark/speculative_quality.py
```

质量门槛：

```text
标准答案准确率 >= 75%
严格单字母格式率 >= 75%
speculative accuracy >= baseline accuracy
speculative format rate >= baseline format rate
16 题必须全部收到成功响应
```

75% 是防止完全失效的 sanity floor，不是模型能力目标。正式 target 只有 1.5B，实际为 13/16；
关键是三种 speculative 方案不能低于 baseline。

## 12. 一键运行正式矩阵

先检查端口/GPU：

```bash
ss -ltnp | rg ':8272\b' || true
env -u LD_LIBRARY_PATH nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory --format=csv
```

确认正式输出不存在。runner 默认拒绝覆盖，这是为了保护证据：

```bash
test ! -e artifacts/g08_speculative_decoding_matrix.json
test ! -e benchmarks/raw/g08
```

运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g08_speculative_matrix.py
```

屏幕顺序类似：

```text
G08 baseline concurrency=1 repeat=1/3
...
G08 baseline closed-answer quality suite
G08 spec1 concurrency=1 repeat=1/3
...
G08 spec5 closed-answer quality suite
```

不要因某一轮数值看起来不好而中途删除。性能回退也是结果；只有服务崩溃、配置错误或实验混杂
才需要修正并重跑。

## 13. 正式 artifact 的目录结构

```text
artifacts/g08_speculative_decoding_matrix.json
benchmarks/processed/g08_speculative_decoding_matrix.json
benchmarks/raw/g08/
├── baseline/
│   ├── concurrency-1/repeat-01/
│   ├── concurrency-16/repeat-03/
│   ├── quality-suite.json
│   ├── lifecycle-nvml.jsonl
│   ├── engine.log
│   └── variant.json
├── spec1/
├── spec3/
└── spec5/
```

每个 repeat 目录包含：

- `*-requests.jsonl`：每个请求的文本、tokens、TTFT、ITL、E2E；
- `*-requests.parquet`：同一请求数据的列式版本；
- `*-nvml.jsonl`：计量窗口 GPU 时间序列；
- `*-summary.json`：聚合性能和 counter delta。

## 14. 五步验收检查

### 第一步：矩阵完整

```bash
jq '{pass, matrix_complete, expected_run_count, actual_run_count,
     validation_failures}' artifacts/g08_speculative_decoding_matrix.json
```

预期：

```json
{
  "pass": true,
  "matrix_complete": true,
  "expected_run_count": 24,
  "actual_run_count": 24,
  "validation_failures": []
}
```

### 第二步：实际 runner 和 speculative 参数

```bash
jq '.variants
  | to_entries[]
  | {variant: .key,
     runner: .value.engine_resolution.model_runner,
     method: .value.engine_resolution.method,
     tokens: .value.engine_resolution.spec_tokens}' \
  artifacts/g08_speculative_decoding_matrix.json
```

baseline 的 method/tokens 为 null；其他分别是 draft_model 和 1/3/5；runner 都是 V1。

### 第三步：接受率

```bash
jq '.variants
  | to_entries[]
  | .key as $v
  | .value.concurrencies
  | to_entries[]
  | {variant: $v, concurrency: .key,
     acceptance_rate: .value.acceptance.acceptance_rate,
     acceptance_length: .value.acceptance.acceptance_length}' \
  artifacts/g08_speculative_decoding_matrix.json
```

baseline 的 acceptance 为 null 是正确语义，不要改成 0；0 会错误表示“启用了 speculative 但
一个 token 都没接受”。

### 第四步：质量

```bash
jq '.variants
  | to_entries[]
  | {variant: .key,
     correct: .value.quality_suite.correct_tasks,
     tasks: .value.quality_suite.task_count,
     accuracy: .value.quality_suite.accuracy,
     format_rate: .value.quality_suite.strict_format_rate,
     baseline_match: .value.quality_suite.baseline_comparison.answer_match_rate}' \
  artifacts/g08_speculative_decoding_matrix.json
```

baseline 的 `baseline_match` 为 null；其他应为 1.0。

### 第五步：请求没有少生成

```bash
jq '[.records[].runs[].sequence_agreement.completion_token_count_failures]
    | flatten | length' \
  artifacts/g08_speculative_decoding_matrix.json
```

预期为 `0`。

## 15. 怎样读正式结果

### 15.1 并发 1

```text
baseline 159.61 tok/s
Spec1   158.44 tok/s  (-0.73%)
Spec3   125.25 tok/s  (-21.53%)
Spec5   101.95 tok/s  (-36.13%)
```

Spec1 基本持平，但标准差 5.52 tok/s，不能把单轮偶然超过 baseline 写成确定加速。

### 15.2 并发 16

```text
baseline 2337.20 tok/s
Spec1   2031.27 tok/s  (-13.09%)
Spec3   1428.39 tok/s  (-38.88%)
Spec5   1057.27 tok/s  (-54.76%)
```

普通 target 在高并发 continuous batching 下更高效，额外 draft 路径伤害更明显。

### 15.3 接受率与接受长度一起看

并发 16：

```text
Spec1 acceptance 78.30%, length 1.783
Spec3 acceptance 62.28%, length 2.868
Spec5 acceptance 53.13%, length 3.657
```

Spec5 每轮推进最多，但每个 token 的总开销仍更大。优化目标是 wall-clock throughput/latency，
不是最大化 acceptance length。

## 16. 第一次失败实验教会了什么

第一次正式尝试也跑完 24 个单元，但：

```text
baseline -> V2 Model Runner
Spec1/3/5 -> 因 draft_model 自动回退 V1
```

这份实验的请求都成功，数据也“看起来完整”，但因控制变量错误不能用于 G08。失败证据保存在：

```text
artifacts/g08_model_runner_confounded_failure.json
artifacts/g08_model_runner_confounded_failure_analysis.json
benchmarks/raw/g08_failures/model_runner_confounded/
```

检查分类：

```bash
jq '{classification, matrix_complete, measured_request_count,
     request_failures, observations, corrective_action}' \
  artifacts/g08_model_runner_confounded_failure_analysis.json
```

科学实验中，“命令成功退出”不等于“比较有效”。

## 17. 常见故障与定位顺序

### 17.1 Target 或 draft 路径不存在

错误：

```text
FileNotFoundError: model directory does not exist
```

处理顺序：

1. 用 `ls -ld` 检查 snapshot；
2. 检查 YAML 相对路径从 `configs/serve/` 解析，而不是从当前 shell 解析；
3. 用本章第 5 节 Python 命令打印最终绝对路径；
4. 不要用空目录绕过。

### 17.2 端口 8272 已占用

```bash
ss -ltnp | rg ':8272\b'
ps -fp REPLACE_PID
```

只终止你确认属于旧 KVForge/vLLM 的进程，不要无差别 `pkill python`。

### 17.3 GPU 看似仍被占用

```bash
env -u LD_LIBRARY_PATH nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory --format=csv
```

正式 runner 使用 process group 终止 supervisor 和所有 vLLM children。若有残留，先读对应
engine/supervisor log，再确认 PID 所属。

### 17.4 Speculative counter 是 null

按顺序检查：

1. baseline 为 null 是正常；
2. engine log 是否有 `SpeculativeConfig`；
3. `/metrics` 是否可访问；
4. 是否使用当前 vLLM metric 名；
5. measured window 是否真的发出请求。

不要把 null 自动改成 0。null 表示“没有观测到该指标”，0 表示“观测到但计数为零”。

### 17.5 接受率高但吞吐低

这不一定是 bug。继续检查：

- target 是否太小；
- draft/target 参数比；
- 并发是否已经让普通 batching 饱和；
- p95 ITL 是否增加；
- speculative tokens 是否过多；
- 实际 model runner 是否一致。

### 17.6 正式输出已存在

runner 会报拒绝覆盖。不要删除正式证据。创建新实验：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g08_speculative_matrix.py \
  --raw-root benchmarks/raw/g08_experiment_02 \
  --output artifacts/g08_experiment_02.json \
  --processed-output benchmarks/processed/g08_experiment_02.json
```

## 18. 怎样设计下一轮更可能受益的实验

一次只改变一个主要变量。可选方向：

1. 保持 draft 0.5B，换更大的 target；
2. 保持模型，增加输出长度；
3. 扫描并发 1/2/4/8，而不是只追求高 QPS；
4. 比较 draft_model 与当前 vLLM 支持的其他 speculative method；
5. 记录 target/draft 权重大小比；
6. 保留相同 runner、dtype、graph、prefix-cache 和 sampling。

每次都必须重新记录模型 revision、runtime version、engine log effective config 和质量套件。

## 19. 实验记录模板

复制以下内容到你的实验笔记：

```text
实验名称：
Git commit：
日期/主机：
GPU/driver：
vLLM version：
Target path/revision/SHA：
Draft path/revision/SHA：
Model runner：
Spec method/tokens：
Input/output length：
Concurrency/requests/repeats/warmup：
Prefix cache/compile/graph：

Baseline tok/s ± std：
Spec tok/s ± std：
TTFT/ITL：
Acceptance rate/length：
Position acceptance：
Quality accuracy/format/baseline match：
Request failures：

结论：
适用边界：
失败或异常：
下一步只改变的变量：
```

## 20. 小练习

1. 用正式 artifact 手算 Spec3 并发 16 的 acceptance length，并与 JSON 比较。
2. 找出 Spec5 position 0 与 position 4 接受率的差异，解释为什么后部更低。
3. 计算 Spec1 并发 16 相对 baseline 的吞吐百分比，不要只看绝对值。
4. 在不启动 GPU 的情况下，让临时配置写 `spec_tokens: 0`，确认 validator 拒绝。
5. 阅读第一次失败的 baseline/spec1 engine log，指出 model runner 混杂证据。
6. 说明为什么 baseline acceptance 应是 null 而不是 0。
7. 说明为什么 128-token 全文 exact match 适合作为诊断，但不应是唯一质量门槛。

## 21. 本章验收问题

如果你能独立回答以下问题，本章就学会了：

- draft model 做了什么，target 为什么仍然是最终裁决者？
- acceptance rate 和 acceptance length 的分母分别是什么？
- 为什么更多 speculative tokens 可能降低吞吐？
- 为什么高并发可能比低并发更不适合当前 speculative 组合？
- 怎样从 engine log 证明实际加载了 draft？
- 怎样排除 warmup 对 counter 的污染？
- 为什么要把所有 variant 固定到同一个 model runner？
- 怎样区分“模型本身答错”与“speculative 导致质量回退”？
- 哪些字段同时证明矩阵完整、请求成功、质量不退化？

## 22. 代码与证据索引

| 内容 | 路径 |
| --- | --- |
| 配置 schema/校验 | `kvforge/runtime/config.py` |
| vLLM CLI 参数与环境 | `kvforge/serve/vllm_engine.py` |
| Streaming benchmark | `kvforge/benchmark/runner.py` |
| Prometheus counter | `kvforge/benchmark/speculative_metrics.py` |
| G08 聚合与日志审计 | `kvforge/benchmark/speculative_decoding.py` |
| 标准答案质量套件 | `kvforge/benchmark/speculative_quality.py` |
| 正式 runner | `scripts/run_g08_speculative_matrix.py` |
| 正式 artifact | `artifacts/g08_speculative_decoding_matrix.json` |
| 原始证据 | `benchmarks/raw/g08/` |
| 报告 | `reports/g08_speculative_decoding_report.md` |
| 第一次失败 | `artifacts/g08_model_runner_confounded_failure_analysis.json` |

本章最重要的结论不是“Speculative Decoding 很快”，而是：只有在同一 runner、同一 target、
同一 workload 下，同时测接受率、吞吐、延迟和质量，才能判断它是否适合当前系统。
