# 从零理解并复现同步 GRPO 与异步 Rollout

本章对应 `RL_VLLM.md` 的 E9 和实施矩阵 G10。读完并实际执行后，你应该能够：

1. 说清楚 rollout、trainer、behavior policy、current policy 和 policy lag；
2. 区分“HTTP 请求并发”和“采样—训练流水线异步”；
3. 理解异步 GRPO 为什么必须保存生成时的 token ID 与 log-prob；
4. 手动运行一次同步/异步 smoke test；
5. 运行同步 3 轮、异步 3 轮的正式矩阵；
6. 从 JSON 中验证 lag、重叠、权重 hash、cache reset、吞吐和质量；
7. 正确解释“实验完整但部署门失败”的负结果；
8. 定位服务、NCCL、路径、staleness 和数据对齐故障。

本章不要求你预先学过强化学习，但默认你会打开终端、进入目录并运行 Python 命令。所有命令
默认从以下目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

---

## 1. 先建立最小心智模型

语言模型训练可以粗略分成两类工作：

- **Rollout（采样）**：给模型 prompt，让它生成 completion；
- **Update（更新）**：根据 completion 的 reward 计算 loss，再反向传播更新参数。

在 KVForge 的 split 放置中：

```text
物理 GPU0：PyTorch Trainer
  - 加载 BF16 base model
  - 注入 LoRA
  - 计算 log-prob、GRPO loss、backward、optimizer.step

物理 GPU1：vLLM Rollout Server
  - 接收 OpenAI-compatible Completion 请求
  - continuous batching 生成多个 completion
  - 返回文本、token ID 和逐 token log-prob
```

Trainer 更新后，GPU0 和 GPU1 的权重不再相同。KVForge 会：

1. 暂停 GPU1 接收新请求；
2. 通过 NCCL 把 GPU0 合并后的新权重发送给 GPU1；
3. 对发送端与接收端参数计算 SHA-256；
4. 清空旧 policy 的 prefix cache；
5. 发布新的 policy version/cache salt；
6. 恢复服务。

这套协议的目标不是“看起来能继续生成”，而是让每个 rollout 都能回答：它到底由哪个 policy
生成、训练时 trainer 已经是哪个 policy、两者相差多少版本。

---

## 2. Policy version 是什么

把模型每次成功更新后的状态编号：

```text
v0 --训练 step 1--> v1 --训练 step 2--> v2 --训练 step 3--> v3
```

Policy version 是逻辑版本号，不是 Git commit，也不是 checkpoint 目录名。每个版本同时绑定：

- `policy_version`：整数版本；
- `weight_hash`：接收端应拥有的参数哈希；
- `cache_salt`：加入请求，隔离不同 policy 的 prefix cache；
- `last_sync_step`：此版本在哪个训练 step 发布；
- `updated_at_utc`：发布时间。

为什么 cache salt 必须随版本变化？假设 prompt 相同，v0 和 v1 的 prefix token 也相同，但
它们经过不同权重得到的 KV tensor 不相同。如果 v1 错用 v0 的 KV cache，输出就不再对应一套
确定权重。版本化 salt 让 cache key 也随 policy 变化。

---

## 3. Policy lag 怎么计算

KVForge 定义：

```text
policy_lag = trainer_policy_version - generation_policy_version
```

例子：

| 生成 batch 的版本 | 消费 batch 时 trainer 版本 | lag | 含义 |
| ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 完全同步 |
| 0 | 1 | 1 | trainer 比行为策略新一步 |
| 2 | 4 | 2 | 两步 stale，本实现拒绝 |
| 3 | 2 | -1 | rollout 来自“未来”，状态错误 |

G10 的配置约束是：

```text
synchronous:            max_policy_lag = 0
asynchronous_prefetch:  max_policy_lag = 1
```

同步 4 步的预期序列是 `[0,0,0,0]`；异步 bounded prefetch 的预期序列是 `[0,1,1,1]`。
任何一步超过上限都会在训练前报错，不允许先更新再在报告中隐藏。

---

## 4. GRPO 里有哪些 log-prob

对 completion 中的每个 token，GRPO 至少涉及：

- `old_log_prob`：生成这个 token 的行为策略概率；
- `current_log_prob`：当前要优化的 policy 对这个 token 的概率；
- `reference_log_prob`：可选的 reference policy 概率，用于 KL 约束。

简化的 ratio 是：

```text
ratio = exp(current_log_prob - old_log_prob)
```

再将 ratio 与 group-normalized advantage 相乘，并做 PPO 风格 clipping：

```text
unclipped = ratio * advantage
clipped   = clamp(ratio, 1-epsilon, 1+epsilon) * advantage
objective = min(unclipped, clipped)
```

关键问题：异步 batch 2 是 v0 生成的，但消费它时 trainer 已经是 v1。如果这时用 v1 重新计算
`old_log_prob`，你得到的是：

```text
错误：old = log p_v1(token)
正确：old = log p_v0(token)，也就是生成时保存的值
```

错误做法会让 ratio 伪装得接近 1，抹掉行为策略与当前策略的差异。程序仍可能正常 backward，
所以这是一类危险的静默正确性错误。

---

## 5. 为什么保存 token ID，而不是只保存文本

考虑 completion 文本：

```text
 5
```

不同 tokenizer 配置、前导空格、特殊 token 和 decode/encode round trip 都可能让重新分词结果
与实际生成 token 不同。逐 token log-prob 必须与 token ID 一一对应；只保存文本后再分词，
可能发生：

- token 数变化；
- EOS 丢失；
- 空格合并方式变化；
- log-prob 写到错误的 mask 位置。

KVForge 请求 vLLM 返回：

```json
{
  "return_token_ids": true,
  "logprobs": 1
}
```

每个 `Rollout` 包含：

```text
prompt_index
generation_index
prompt
completion
completion_tokens
latency_s
backend
token_ids
token_log_probs
```

程序检查 `len(token_ids) == len(token_log_probs)`，且每个 log-prob 都是有限数。训练 batch 直接
拼接原 prompt token 与这些 completion token ID，并把 log-prob 放到 completion mask 的准确
位置。

---

## 6. 什么不算真正的异步训练

### 6.1 一次 rollout 内并发多个 prompt

vLLM backend 会把不同 prompt group 通过线程池并发提交，以便 continuous batching。这能提升
采样吞吐，但 trainer 仍然要等整个 rollout 返回后才开始训练：

```text
rollout(batch 1) --------完成
                         train(batch 1) --------完成
```

这叫 request concurrency，不是异步 rollout/training。

### 6.2 用 `asyncio.gather` 包装顺序工作

如果两个 coroutine 最终都在同一 GPU 上串行，或者 trainer 在第一个 await 处立即等待 rollout，
代码语法是 async，物理时间线仍没有重叠。

### 6.3 先生成很多 batch，再顺序训练

这会产生离线 replay，但 lag 可能不断增长：batch 5 可能来自 v0，而 trainer 已到 v4。没有
上限与行为 log-prob 的“预生成队列”不是本章实现。

---

## 7. KVForge 的 bounded asynchronous prefetch

本实现最多提前一个 batch：

```text
时间 ------------------------------------------------------------>

GPU1: rollout batch1 | rollout batch2 | sync v1 | rollout batch3 | sync v2
GPU0:                | train batch1   |         | train batch2   |

batch1: generated v0, consumed v0, lag 0
batch2: generated v0, consumed v1, lag 1
batch3: generated v1, consumed v2, lag 1
```

更精确的 step 1：

1. 等待 batch 1（v0）生成完成；
2. consumer 确认 trainer 也是 v0，lag=0；
3. 立即提交 batch 2，记录 generation version=v0；
4. GPU0 对 batch 1 计算 reward、log-prob、loss、backward 和 optimizer step；
5. 等待 batch 2 future 完成；
6. 此刻 GPU1 没有在途请求，才允许 pause；
7. 同步 v1 权重、reset prefix cache、校验 hash、commit v1；
8. step 2 消费 batch 2，此时 lag=1。

“同步前 drain”非常重要。若 GPU1 正在生成 batch 2 时写入 v1 权重，同一个序列的前半段可能
用 v0、后半段用 v1，生成轨迹无法归属于任何 policy。

---

## 8. 先读配置

同步配置：

```bash
sed -n '1,240p' configs/rl/qwen_g10_sync.yaml
```

核心字段：

```yaml
rollout_backend: vllm
rollout_schedule: synchronous
max_policy_lag: 0
placement: split
train_device: 0
vllm_url: http://127.0.0.1:8273
weight_transfer_backend: nccl
```

异步配置：

```bash
sed -n '1,240p' configs/rl/qwen_g10_async.yaml
```

只改变调度相关变量：

```yaml
rollout_schedule: asynchronous_prefetch
max_policy_lag: 1
```

服务配置：

```bash
sed -n '1,240p' configs/serve/qwen_g10_async_server.yaml
```

重要字段：

```yaml
cuda_devices: [1]
port: 8273
enable_prefix_caching: true
enable_dev_endpoints: true
weight_transfer_backend: nccl
worker_extension_cls: kvforge.rl.vllm_worker_extension.KVForgeWorkerExtension
```

`enable_dev_endpoints` 和 worker extension 允许受控 pause/resume、NCCL 接收、receiver hash 与
cache reset。不要把该配置直接暴露到不可信网络。

---

## 9. 运行单元正确性测试

先不启动 GPU 服务：

```bash
env -u LD_LIBRARY_PATH python -m pytest -q \
  tests/unit/test_async_rollout.py \
  tests/unit/test_async_metrics.py \
  tests/unit/test_rl_trainer_helpers.py \
  tests/unit/test_g10_runner.py \
  tests/unit/test_rollout_manager.py
```

这些测试分别验证：

| 测试 | 关键不变量 |
| --- | --- |
| `test_async_rollout.py` | 单 future、真实并发窗口、future-policy 拒绝 |
| `test_async_metrics.py` | lag/hash/overlap 矩阵、完整性门与部署门分离 |
| `test_rl_trainer_helpers.py` | token ID 不二次分词、log-prob/mask 对齐 |
| `test_g10_runner.py` | resolved artifact path 不被重复相对解析 |
| `test_rollout_manager.py` | prompt group 并发、返回顺序、token/log-prob 解析 |

预期所有测试通过。单测只能证明逻辑不变量，不能代替双 GPU 的性能和生命周期证据。

---

## 10. 手动启动 vLLM 服务

打开终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python -m kvforge.cli.main serve \
  --config configs/serve/qwen_g10_async_server.yaml
```

等待健康检查：

```bash
env -u LD_LIBRARY_PATH python - <<'PY'
from kvforge.runtime.process_manager import wait_for_http
wait_for_http('http://127.0.0.1:8273/health', [], 240)
print('healthy')
PY
```

若输出 `healthy`，说明 HTTP 服务可用。再验证 token/log-prob：

```bash
env -u LD_LIBRARY_PATH python - <<'PY'
from kvforge.rl.rollout_manager import VLLMRolloutBackend

backend = VLLMRolloutBackend(
    'http://127.0.0.1:8273',
    'kvforge-qwen-g10',
    timeout=60,
)
rows = backend.generate(
    ['What is 2+3? Answer as <answer>N</answer>.'],
    num_generations=2,
    max_tokens=8,
    temperature=0.9,
    top_p=0.95,
    seed=1,
    cache_salt='tutorial-smoke',
)
for row in rows:
    print(row.completion)
    print('token_ids       =', row.token_ids)
    print('token_log_probs =', row.token_log_probs)
    assert len(row.token_ids) == len(row.token_log_probs)
PY
```

文本答案可能不同，但最后一条断言必须通过。

---

## 11. 手动跑同步 smoke test

保持终端 A 的服务运行，在终端 B：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH PYTHONPATH=. \
  ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --config configs/rl/qwen_g10_sync.yaml \
  --max-steps 1
```

你应看到类似：

```text
qwen-g10-sync step=1 loss=... reward=... lag=0 rollout_tok/s=...
```

结果中的关键检查：

```bash
jq '{
  schedule: .rollout_schedule,
  lag: .policy_lag_sequence,
  initial_hash_match,
  prefix_reset_count,
  step_hash_match: (.steps[0].receiver_hash.sha256 == .steps[0].expected_receiver_hash.sha256),
  old_logprob_source: .steps[0].behavior_log_probs_source
}' artifacts/g10/sync/qwen-g10-sync-start000000-end000001.json
```

预期：

```json
{
  "schedule": "synchronous",
  "lag": [0],
  "initial_hash_match": true,
  "prefix_reset_count": 1,
  "step_hash_match": true,
  "old_logprob_source": "vllm_generation_response"
}
```

Smoke test 会改变正在运行的 GPU1 权重。要公平运行另一个模式，必须停止并重启服务，恢复基础
snapshot。不要在同一个已训练服务上直接跑异步，再把它与同步比较。

---

## 12. 手动跑两步异步 smoke test

先在终端 A 按 `Ctrl-C` 停止服务，再重新启动同一服务配置。健康后，在终端 B：

```bash
env -u LD_LIBRARY_PATH PYTHONPATH=. \
  ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --config configs/rl/qwen_g10_async.yaml \
  --max-steps 2
```

应看到 step 1 的 `lag=0` 和 step 2 的 `lag=1`。检查：

```bash
jq '{
  lag: .policy_lag_sequence,
  max_lag: .max_observed_policy_lag,
  allowed_lag: .max_policy_lag,
  overlap_s: .rollout_trainer_overlap_s,
  drain_wait_s: .prefetch_drain_wait_s,
  hash_match: ([.steps[] |
    .receiver_hash.sha256 == .expected_receiver_hash.sha256] | all),
  prefetch: [.steps[].prefetch | select(. != null)]
}' artifacts/g10/async/qwen-g10-async-start000000-end000002.json
```

判断成功：

- `lag == [0,1]`；
- `max_lag <= allowed_lag`；
- `overlap_s > 0`；
- `hash_match == true`；
- 一个 prefetch record 指向 step 2。

---

## 13. 正式矩阵为何每轮都重启服务

训练 step 会真实修改 GPU1 receiver 权重。若按以下顺序运行：

```text
sync repeat 1 -> sync repeat 2 -> async repeat 1
```

但不重启服务，repeat 2 的初始模型已经不是基础模型。不同模式的起点不同，比较无效。

正式 runner 为每个 repeat：

1. 启动全新 vLLM 进程；
2. 等待 health；
3. 从同一 Hugging Face snapshot 加载基础权重；
4. 运行 4-step trainer；
5. 终止服务；
6. 保存 engine log、trainer log、result、rollout JSONL 和双 GPU NVML；
7. 下一轮重新冷启动。

因此正式矩阵包含 6 次模型服务初始化。不要只看 runner 总耗时来估计 4-step 训练耗时。

---

## 14. 运行正式矩阵

先确保没有占用端口 8273 的旧服务：

```bash
ss -ltnp | grep ':8273' || true
nvidia-smi
```

然后运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g10_async_rollout_matrix.py
```

默认配置：

```text
2 modes × 3 repeats × 4 optimizer steps = 24 optimizer steps
```

Runner 拒绝覆盖：

- `benchmarks/raw/g10/`；
- `artifacts/g10_sync_async_matrix.json`；
- `benchmarks/processed/g10_sync_async_matrix.json`。

如这些路径已存在，说明正式证据已经存在。不要删除后无声重跑；新实验使用新名字：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g10_async_rollout_matrix.py \
  --raw-root benchmarks/raw/g10_experiment_02 \
  --output artifacts/g10_experiment_02.json \
  --processed-output benchmarks/processed/g10_experiment_02.json
```

---

## 15. 正式 artifact 的目录结构

```text
benchmarks/raw/g10/
├── server_logs/
├── sync/
│   ├── repeat-01/
│   │   ├── resolved-rl-config.yaml
│   │   ├── trainer.log
│   │   ├── supervisor.log
│   │   ├── engine.log
│   │   ├── lifecycle-nvml.jsonl
│   │   ├── rollouts.jsonl
│   │   ├── policy_state.json
│   │   ├── results/*.json
│   │   └── record.json
│   ├── repeat-02/
│   └── repeat-03/
└── async/
    ├── repeat-01/
    ├── repeat-02/
    └── repeat-03/
```

证据层级：

- `rollouts.jsonl`：每个 completion 的原始文本、token、log-prob、reward、版本；
- trainer result：逐 step loss、lag、hash、sync、cache、timing；
- `record.json`：服务/训练进程生命周期、命令、NVML 摘要和文件 SHA；
- 顶层 matrix：跨 6 轮验证与均值/方差。

聚合结果不能替代原始 rollout；原始 rollout 也不能替代双 GPU 生命周期。

---

## 16. 逐层验收正式结果

### 16.1 矩阵完整性

```bash
jq '{
  matrix_complete,
  experiment_complete,
  pass,
  record_count: (.records | length),
  validation_failures
}' artifacts/g10_sync_async_matrix.json
```

本轮应为：6 个 record、完整性通过、结构 validation failure 为空。

### 16.2 Policy lag

```bash
jq -r '.records[] |
  [.mode, (.repeat|tostring), (.result.policy_lag_sequence|tostring),
   (.result.max_observed_policy_lag|tostring),
   (.result.max_policy_lag|tostring)] | @tsv' \
  artifacts/g10_sync_async_matrix.json
```

预期同步三行 `[0,0,0,0]`，异步三行 `[0,1,1,1]`。

### 16.3 权重 hash

```bash
jq -e '[
  .records[].result.steps[] |
  .receiver_hash.sha256 == .expected_receiver_hash.sha256
] | all' artifacts/g10_sync_async_matrix.json
```

输出 `true` 才通过。

### 16.4 Cache reset

```bash
jq -r '.records[] |
  [.mode, .repeat, .result.prefix_reset_count, .result.target_step] | @tsv' \
  artifacts/g10_sync_async_matrix.json
```

每行 reset count 应等于 4。

### 16.5 Behavior log-prob provenance

```bash
jq -e '[
  .records[].result.steps[].behavior_log_probs_source
] | all(. == "vllm_generation_response")' \
  artifacts/g10_sync_async_matrix.json
```

### 16.6 真实重叠

```bash
jq -r '.records[] | select(.mode == "asynchronous_prefetch") |
  [.repeat, .result.rollout_trainer_overlap_s,
   .result.prefetch_drain_wait_s] | @tsv' \
  artifacts/g10_sync_async_matrix.json
```

本轮 overlap 每次约 0.277 秒，drain wait 约 0.179–0.222 秒。

---

## 17. 怎样读性能结果

直接读取比较：

```bash
jq '.comparison' artifacts/g10_sync_async_matrix.json
```

本轮核心结果：

```text
training wall:      async +6.32%  （更慢）
optimizer steps/s:  async -6.10%  （更慢）
rollout token/wall: async +14.40% （更高，但受生成长度影响）
```

为什么 token/s 更高但 step/s 更低？completion 会遇 EOS 提前停止。异步策略质量下降后更常生成
到 24-token 上限，总 token 数变多；分子变大不代表完成一个固定训练 step 更快。

本实验每轮 optimizer step 固定为 4，所以 `optimizer_steps_per_s` 是更公平的端到端指标。若要
严格比较生成内核吞吐，应固定输出长度或设置 ignore EOS，但那又不同于真实 RL rollout。

### 17.1 手算 relative delta

```text
relative delta = (async_mean - sync_mean) / sync_mean * 100%
```

以 step/s 为例：

```text
(0.4951 - 0.5273) / 0.5273 * 100% = -6.10%
```

负号表示异步更低。

---

## 18. 怎样读质量门

```bash
jq '{
  experiment_complete,
  deployment_gate_pass,
  quality_gate_failures,
  exact_answer: .comparison.exact_answer_rate,
  reward: .comparison.reward_mean
}' artifacts/g10_sync_async_matrix.json
```

本轮：

```text
sync exact-answer mean:  72.92%
async exact-answer mean: 45.83%
absolute delta:          -27.08 percentage points

sync reward mean:        2.130
async reward mean:       1.385
absolute delta:          -0.745
```

部署门分别允许最多下降 10 个百分点和 0.25，因此两项失败。

不要说“异步实现失败”。准确说法是：

> 异步机制、证据矩阵和安全不变量验收完成；当前一步 stale 的 0.5B/4-step 配置不通过质量门，
> 所以默认保持同步。

---

## 19. 双 GPU NVML 怎么看

查看某一轮：

```bash
jq '.lifecycle_nvml' benchmarks/raw/g10/async/repeat-01/record.json
```

字段：

- `samples`：该 GPU 的采样数；
- `baseline_memory_bytes`：monitor 启动时显存；
- `peak_memory_bytes`：整个服务+训练生命周期峰值；
- `peak_increment_from_baseline_bytes`：相对初始增量；
- `mean_gpu_utilization_percent`：包含大量服务启动/停止空闲时间的均值；
- `peak_gpu_utilization_percent`：采样点最大利用率；
- `peak_power_watts`：采样点最大功率。

为什么 trainer result 的 peak allocated 小于 NVML？

- PyTorch allocated 只统计当前进程由 caching allocator 分配且仍使用的 tensor；
- reserved 包括 allocator 保留；
- NVML 还包括 CUDA context、NCCL、workspace、其他进程与驱动开销。

不同口径不能直接相减后称为“框架开销”。

---

## 20. 第一次路径失败教会了什么

第一次正式 runner 写入：

```yaml
result_dir: benchmarks/raw/g10/sync/repeat-01/results
```

但 resolved config 自己位于：

```text
benchmarks/raw/g10/sync/repeat-01/resolved-rl-config.yaml
```

配置加载器按设计将相对路径相对于配置目录解析，最终得到：

```text
benchmarks/raw/g10/sync/repeat-01/
  benchmarks/raw/g10/sync/repeat-01/results
```

Trainer 6 次都成功，聚合器却在预期目录找不到 result。失败证据保存在：

```text
artifacts/g10_path_resolution_failure.json
artifacts/g10_path_resolution_failure_analysis.json
benchmarks/raw/g10_failures/path_resolution/
```

修复是写入绝对 run directory，并增加单测。这里的通用经验：

1. 生成配置时明确相对路径的基准；
2. 聚合器找不到文件时，先 `find`，不要先认定 trainer 失败；
3. trainer exit code、日志、result 文件是三个不同证据；
4. 失败运行不要覆盖，修复后使用全新目录重跑。

---

## 21. 常见故障：服务启动失败

### 症状

```text
server not ready after 240s
```

### 检查顺序

```bash
ss -ltnp | grep ':8273' || true
tail -200 benchmarks/raw/g10/sync/repeat-01/supervisor.log
tail -200 benchmarks/raw/g10/sync/repeat-01/engine.log
nvidia-smi
```

常见原因：

- 端口被旧服务占用；
- GPU1 有其他模型，显存不足；
- vLLM 虚拟环境路径错误；
- 模型 snapshot 不完整；
- `LD_LIBRARY_PATH` 被 ADS 库污染。

本机命令统一使用 `env -u LD_LIBRARY_PATH`，避免 ADS 的 OpenSSL/系统库覆盖运行时依赖。

---

## 22. 常见故障：NCCL 同步超时

### 症状

- trainer 停在 synchronizer initialization/send；
- receiver 没返回 hash；
- 第一次 collective 超时。

### 检查

```bash
grep -n 'NCCL\|receiver\|timeout' benchmarks/raw/g10/*/repeat-*/trainer.log
env | grep '^NCCL_' || true
```

当前机器已知稳定回退：

```bash
export NCCL_P2P_DISABLE=1
```

Trainer 在 NCCL backend 下会自动设置该变量。不要在报告中把稳定回退写成默认 P2P 已正常。

每个 repeat 使用不同 `nccl_master_port`，降低前一轮端口残留带来的冲突。

---

## 23. 常见故障：log-prob 数量不匹配

### 症状

```text
vLLM must return one finite behavior log-probability per generated token
```

或：

```text
rollout N has X behavior log-probs for Y completion tokens
```

### 含义

训练不能证明 old log-prob 与生成 token 对齐，因此主动停止。

### 检查

1. 请求是否包含 `return_token_ids=true`、`logprobs=1`；
2. vLLM 版本是否改变 Completion response schema；
3. token IDs 是仅 completion，还是 prompt+completion；
4. 是否在训练前截断 token，却没同步截断 log-prob；
5. 是否出现 `None` 或非有限值。

不要用“按最短长度 zip”回退，那会静默丢 token 并改变 loss mask。

---

## 24. 常见故障：lag 超限

### 症状

```text
policy lag 2 outside [0, 1] at step ...
```

可能原因：

- queue 中不止一个预生成 batch；
- policy version 在物理同步前提前 commit；
- resume 后 trainer/policy state 不一致；
- pending rollout 被错误重复消费；
- 服务没重启却重置了本地 trainer。

检查 replay：

```bash
jq -c '{step, policy_version, trainer_policy_version, policy_lag, cache_salt}' \
  benchmarks/raw/g10/async/repeat-01/rollouts.jsonl | head -20
```

修复版本关系，而不是提高 `max_policy_lag` 来让错误消失。

---

## 25. 常见故障：receiver hash 不一致

### 症状

```text
receiver weight hash mismatch
```

系统会停止，不发布 candidate policy。检查：

- sender 是否 merge 了正确 LoRA；
- tensor 名称、形状、dtype 和顺序；
- packed transfer buffer 是否完整；
- receiver extension 是否加载；
- 是否在 rollout in-flight 时写权重；
- 是否重用了上轮服务或旧 policy state。

不要禁用 hash gate。能生成文本不代表接收了完整正确的权重。

---

## 26. 常见故障：有重叠但没有加速

这是本轮真实结果，不一定是 bug。端到端收益取决于：

```text
可隐藏时间 = min(rollout_time, trainer_work_time)
剩余等待   = max(rollout_time - trainer_work_time, 0)
```

若 trainer-work 0.06 秒、rollout 0.16 秒：

```text
最多隐藏约 0.06 秒
仍需等待约 0.10 秒
```

此外还有不能重叠的：

- pause/resume；
- 权重发送与 receiver hash；
- prefix cache reset；
- checkpoint save；
- probe generation。

异步收益更可能出现在 trainer compute 较重、rollout 相对短的区域；但 lag 造成的质量风险也可能
随更新幅度增大。性能和质量必须同时测。

---

## 27. 新实验建议

每次只改变一个主变量，并使用全新 artifact 路径。

### 实验 A：学习率扫描

目的：判断一步 staleness 的质量回归是否因 `learning_rate=0.002` 更新过大。

建议：

```text
learning_rate ∈ {2e-3, 1e-3, 5e-4, 1e-4}
```

每档仍需同步/异步同 seed、多轮对照。

### 实验 B：增加 trainer compute

可提高 prompts、generations 或模型规模，观察 trainer-work 是否能覆盖 rollout。必须同时监控
GPU0 显存和质量；不要为了“证明加速”只选有利结果。

### 实验 C：固定 completion 长度

用于更纯粹比较 token throughput。它改变 RL workload 语义，因此应与真实 EOS workload 分开
报告。

### 实验 D：lag-aware clipping

比较不同 lag 的 importance ratio、clip fraction 和 KL。需要新的数值测试与部署门，不能直接在
正式默认路径上修改。

---

## 28. 实验记录模板

复制下面模板到自己的实验笔记：

```markdown
# G10 extension experiment

## Provenance
- Git commit:
- Date/time/timezone:
- Host/GPU:
- PyTorch/CUDA/NCCL/vLLM:
- Model snapshot revision:
- Config paths:
- Raw root:

## Controlled variables
- model:
- prompts_per_step:
- num_generations:
- max_completion_len:
- learning_rate:
- clip_epsilon:
- beta:
- weight transfer:
- max policy lag:

## Matrix
- synchronous repeats:
- asynchronous repeats:
- optimizer steps per repeat:
- service restarted per repeat: yes/no

## Integrity gates
- matrix complete:
- expected lag sequences:
- max lag:
- receiver hash all match:
- prefix reset count:
- behavior log-prob source:
- dual-GPU NVML present:

## Performance
- training wall mean/stdev:
- optimizer steps/s mean/stdev:
- rollout tokens/wall mean/stdev:
- overlap:
- drain wait:
- peak VRAM:

## Quality
- exact-answer mean/stdev:
- reward mean/stdev:
- deployment thresholds:
- deployment gate pass:

## Failures and boundaries
- failed processes:
- preserved failure artifacts:
- confounders:
- claims not supported:
```

---

## 29. 自测练习

### 练习 1

Batch 由 v3 生成，消费时 trainer 是 v4。lag 是多少？

答案：`4 - 3 = 1`。

### 练习 2

为什么一次 rollout 的 8 个 prompt 并发不等于异步训练？

答案：因为 trainer 仍在等待同一个 rollout 全部完成，没有与下一批生成发生物理时间重叠。

### 练习 3

为什么 stale rollout 不能用 current model 重算 old log-prob？

答案：old 必须代表生成 token 的行为策略；重算会把 v0 轨迹伪装为 v1 概率，改变 ratio。

### 练习 4

异步 token/s 提高、step/s 降低，能否说异步更快？

答案：不能。生成长度不同会改变 token 分子；固定 step 的端到端吞吐显示更慢。

### 练习 5

`experiment_complete=true`、`deployment_gate_pass=false` 是否矛盾？

答案：不矛盾。前者表示实验完整可信，后者表示被测方案的质量/性能不满足部署标准。

---

## 30. 本章最终验收清单

你应能亲自完成：

- [ ] 解释 policy version 与 cache salt 的关系；
- [ ] 手算 policy lag；
- [ ] 说明 behavior/current/reference log-prob 的区别；
- [ ] 运行异步 pipeline 单测；
- [ ] 从 vLLM 读取 token IDs 与 token log-probs；
- [ ] 跑 1-step 同步 smoke；
- [ ] 跑 2-step 异步 smoke，并看到 `[0,1]`；
- [ ] 运行或检查 6-cell 正式矩阵；
- [ ] 验证 24 个 step 的 receiver hash；
- [ ] 验证三轮异步 overlap 大于 0；
- [ ] 解释 drain wait 为什么仍存在；
- [ ] 独立计算 step/s 相对变化；
- [ ] 独立检查 exact-answer/reward deployment gate；
- [ ] 找到并解释第一次路径失败证据；
- [ ] 不把当前负质量结果写成默认可部署。

对应实现与证据：

- `kvforge/rl/async_rollout.py`；
- `kvforge/rl/rollout_manager.py`；
- `kvforge/rl/trainer.py`；
- `kvforge/rl/async_metrics.py`；
- `scripts/run_g10_async_rollout_matrix.py`；
- `artifacts/g10_sync_async_matrix.json`；
- `benchmarks/raw/g10/`；
- `reports/g10_async_rollout_report.md`。
