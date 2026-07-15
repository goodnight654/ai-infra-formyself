# G10 / E9 同步 GRPO 与异步 Rollout 验收报告

日期：2026-07-16

训练实现 commit：`6fe0fca152615cf8023555bd16323f7d1e000670`

聚合语义 commit：`aa4fb930acf50cff478617782e9a1e5c2b3a5c79`

## 结论

G10 的实现、实测与证据链已完成，但当前异步策略**不通过部署质量门**。

正式矩阵使用 Qwen2.5-0.5B-Instruct，在物理 GPU0 训练 LoRA、物理 GPU1 运行 vLLM。
同步和 bounded asynchronous prefetch 各独立冷启动 3 次，每次 4 个 optimizer step，共完成
24 个真实训练步。6 次训练均成功；每一步的 trainer/receiver 权重 SHA-256 一致，prefix cache
均在版本发布前重置。同步 lag 序列全部为 `[0,0,0,0]`，异步全部为 `[0,1,1,1]`，没有超过
配置上限 1。

异步流水线确实发生了物理重叠：每轮累计重叠约 0.277 秒，不是把一次 rollout 内的多个 HTTP
请求并发称作“异步训练”。但训练侧在后续 step 只有约 0.05–0.06 秒可与 0.15–0.17 秒 rollout
重叠，因此每轮仍需等待约 0.18–0.22 秒才能安全进入权重同步。最终 optimizer steps/s 比同步
低 6.10%，训练墙钟高 6.32%。

更重要的是，一步 stale policy 使 exact-answer 均值从 72.92% 降到 45.83%，平均 reward 从
2.130 降到 1.385。两项分别下降 27.08 个百分点和 0.745，超过预设部署门槛。因此当前默认
仍应使用同步 GRPO；异步能力保留为受限实验选项，不能默认启用。

## “实验通过”与“部署通过”为什么分开

正式 artifact 中：

- `experiment_complete=true`、`pass=true`：矩阵完整，结构、哈希、lag、NVML 和数值校验通过；
- `deployment_gate_pass=false`：当前异步方案质量回归，不能上线；
- `validation_failures=[]`：没有证据完整性错误；
- `quality_gate_failures`：明确列出 exact-answer 与 reward 两项回归。

把负质量结论写成 `pass=false` 会把“系统跑坏了”和“方案实测不值得用”混在一起。聚合语义
commit 只重新分类门槛，没有修改 6 份训练结果、rollout、NVML 或性能数据；artifact 中保留
`aggregation_history`、原实现 commit 和重新聚合 commit。

## 正式实验设计

| 变量 | 设置 |
| --- | --- |
| 模型 | Qwen2.5-0.5B-Instruct，revision `7ae55760…ef9a775` |
| Trainer | 物理 GPU0，BF16 base + FP32 LoRA，Fused AdamW |
| Rollout | 物理 GPU1，vLLM 0.25.1，V1 runner，eager |
| 权重同步 | NCCL，`NCCL_P2P_DISABLE=1`，每步 receiver SHA-256 校验 |
| Policy cache | 每次权重发布前 reset prefix cache，生成使用版本化 cache salt |
| 每步形状 | 2 prompts × 4 generations，completion 上限 24 tokens |
| 训练步 | 每轮 4 步 |
| 重复 | 同步 3 轮、异步 3 轮；每轮重启 vLLM、恢复同一基础权重 |
| 同步 lag | 上限 0，预期 `[0,0,0,0]` |
| 异步 lag | 上限 1，预期 `[0,1,1,1]` |
| 系统采样 | 0.2 秒 NVML，覆盖两张物理 GPU 的完整服务/训练生命周期 |
| 质量门 | async exact-answer 不低于 sync 10 个百分点以上；reward 不低于 0.25 以上 |

模型 config、tokenizer 和 safetensors 的文件大小/SHA-256 位于
`artifacts/g10_sync_async_matrix.json.model_provenance`。同一 artifact 还记录 PyTorch、CUDA、
NCCL、vLLM、两张 GPU 型号，以及关键实现文件 SHA-256。

## 真正的异步协议

实现只允许一个 next-rollout future 在途：

```text
初始状态：trainer v0，vLLM receiver v0

step 1:
  消费由 v0 生成的 batch 1         -> lag 0
  同时提交 batch 2（仍由 v0 生成）
  GPU0 用 batch 1 训练 v0 -> v1
  等待 batch 2 完成
  pause vLLM -> 同步 v1 -> reset cache -> resume

step 2:
  trainer 已为 v1，消费 v0 的 batch 2 -> lag 1
  同时提交 batch 3（由 v1 生成）
  GPU0 训练；同步前再次 drain future
```

不允许在 rollout 尚未完成时改变 vLLM 权重。这样牺牲一部分潜在重叠，但保证一个请求不会在
生成过程中混用两个 policy，也保证 receiver hash 和 cache version 是可线性化的。

`AsyncRolloutPipeline` 的关键不变量：

1. 同时最多一个 future；重复 `submit` 立即报错；
2. 每个 request 携带 `step`、`policy_version`、`cache_salt` 和采样 seed；
3. consumer 计算 `trainer_version - generation_version`，小于 0 或超过上限立即停止；
4. `take()` 完成后才允许 pause/sync/reset；
5. overlap 只计算 rollout 时间区间与 trainer-work 时间区间的交集。

## 为什么必须保存生成时的 log-prob

同步 GRPO 可以在更新前用本地模型重新计算 old log-prob；异步时，batch 2 来自 v0，而本地
trainer 已经是 v1。若再用 v1 重算 old log-prob，PPO/GRPO ratio 的分母就不是行为策略，
staleness 被悄悄抹掉。

KVForge 向 vLLM Completion API 请求：

```json
{
  "return_token_ids": true,
  "logprobs": 1
}
```

每个 rollout 保存生成 token ID 与对应 raw token log-prob。训练 batch 使用这些 token ID，
不把 completion 文本二次分词；行为 log-prob 只写入 completion mask 对应位置。长度不一致、
`None`、NaN 或 Inf 都会失败。正式 24 步的 `behavior_log_probs_source` 全部为
`vllm_generation_response`。

## 正式性能结果

表中是 3 轮均值；`±` 后为样本标准差。

| 指标 | 同步 | 异步 prefetch | 异步相对同步 |
| --- | ---: | ---: | ---: |
| 训练墙钟 / 4 steps | 7.602 ± 0.415 s | 8.082 ± 0.186 s | +6.32% |
| Optimizer steps/s | 0.5273 ± 0.0297 | 0.4951 ± 0.0115 | -6.10% |
| Rollout tokens / training-wall s | 58.49 ± 14.50 | 66.91 ± 3.33 | +14.40% |
| Trainer peak allocated | 2.328 GB | 2.354 GB | +1.12% |
| 累计 rollout/trainer overlap | 0 | 0.2767 ± 0.0005 s | 真正发生重叠 |

`rollout tokens / training-wall s` 不能单独宣称异步更快：异步质量下降后更常生成到 24-token
上限，而同步更常提前 EOS，两个模式的实际 token 数不同。Optimizer step/s 对每轮固定 4 步，
是本实验更稳妥的端到端吞吐指标；它显示异步更慢。

异步三轮的累计 drain wait 分别为 0.179、0.206、0.222 秒。step 1 的模型 forward/backward
和首次路径约 0.42–0.46 秒，可完全隐藏下一批 0.16 秒 rollout；后续 trainer-work 约
0.05–0.06 秒，无法隐藏 0.15–0.17 秒 rollout，因此出现约 0.09–0.11 秒等待。

## 质量与 staleness

| 指标 | 同步 | 异步 prefetch | 绝对变化 | 部署门 |
| --- | ---: | ---: | ---: | --- |
| Exact-answer rate | 72.92% | 45.83% | -27.08 points | 失败（最多 -10 points） |
| Mean reward | 2.130 | 1.385 | -0.745 | 失败（最多 -0.25） |

同步三轮 exact-answer 分别为 84.38%、50.00%、84.38%；异步为 50.00%、43.75%、43.75%。
样本很小且同步方差较高，所以不能把差值外推为通用的 37.14% 相对退化；但三轮异步都低于
同步中位数，且两项预注册门槛均明显失败，足以拒绝当前配置的默认部署。

异步 lag 序列三轮均为 `[0,1,1,1]`。这表明质量差异与设计中的一步 staleness 同时出现，
但本实验没有证明唯一因果机制。要进一步归因，需要增加样本、固定 completion 长度、扫描
learning rate/clip epsilon，并比较 lag-aware correction 或 importance weight clipping。

## 哈希、Cache 与双 GPU 证据

每轮 4 个 step 均满足：

- `initial_hash_match=true`；
- `receiver_hash.sha256 == expected_receiver_hash.sha256`；
- policy version 从 v0 到 v4；
- `prefix_reset_count=4`；
- 新 policy 只在权重同步和 cache reset 后 commit；
- 失败时 policy manager 回滚到 previous policy。

每轮 NVML 文件包含约 138–145 个双 GPU 样本。物理 GPU0 的生命周期峰值约 8.51–9.33 GB，
物理 GPU1 约 18.98 GB。GPU1 峰值主要包含 vLLM 权重与预分配 KV cache，不能解释为真实
生成 token 实占；trainer 内部的 `torch.cuda.max_memory_allocated` 约 2.28–2.35 GB，与进程外
NVML 的 CUDA context、allocator reserved 和其他开销口径不同。

## 首次正式运行失败审计

第一次正式运行的 6 个 trainer 均完成 4 步、没有 traceback，但聚合器找不到结果文件。
根因是 resolved config 位于 `run_dir` 内，却写入了相对 `result_dir`；配置加载器再次相对
`run_dir` 解析，产生重复的 `run_dir/benchmarks/raw/g10/...` 路径。

失败证据没有覆盖：

- `artifacts/g10_path_resolution_failure.json`；
- `artifacts/g10_path_resolution_failure_analysis.json`；
- `benchmarks/processed/g10_path_resolution_failure.json`；
- `benchmarks/raw/g10_failures/path_resolution/`。

修复 commit `6fe0fca` 将 run directory 绝对化，并增加 regression test，随后使用全新 raw
目录、全新服务冷启动重跑 6 次。只有第二轮被认定为正式矩阵。

## 复现与验收

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python scripts/run_g10_async_rollout_matrix.py
```

Runner 默认拒绝覆盖已有正式输出。新实验必须指定三个全新路径：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g10_async_rollout_matrix.py \
  --raw-root benchmarks/raw/g10_experiment_02 \
  --output artifacts/g10_experiment_02.json \
  --processed-output benchmarks/processed/g10_experiment_02.json
```

检查实验完整性：

```bash
jq -e '
  .experiment_complete == true and
  .matrix_complete == true and
  .pass == true and
  (.validation_failures | length) == 0 and
  ([.records[].result.policy_lag_sequence] | length) == 6
' artifacts/g10_sync_async_matrix.json
```

检查部署门（当前命令预期退出非零，因为异步质量不通过）：

```bash
jq -e '
  .deployment_gate_pass == true and
  (.quality_gate_failures | length) == 0
' artifacts/g10_sync_async_matrix.json
```

单元与全量回归：

```bash
env -u LD_LIBRARY_PATH python -m pytest -q \
  tests/unit/test_async_rollout.py \
  tests/unit/test_async_metrics.py \
  tests/unit/test_rl_trainer_helpers.py \
  tests/unit/test_g10_runner.py

env -u LD_LIBRARY_PATH python -m pytest -q
```

## 验收边界

G10 完成的范围是：单机双 GPU、split placement、Qwen2.5-0.5B、一步 bounded staleness、
每步 2×4 rollout、4 个训练步和 3 次独立重复。它证明异步流水线、行为策略 log-prob、
policy-lag gate、权重/cache 安全、双 GPU 证据和 sync/async 对照均已实现；它同时证明当前
配置不应部署异步模式。

不能外推到更大模型、长 rollout、更重 trainer compute、多步 lag、独立 rollout 集群或更低
learning rate。特别是当 trainer compute 远长于 rollout 时，重叠可能带来速度收益；本轮短
训练无法代表该区域。
