# 教程 06：从零理解并运行 GRPO

本章面向没有强化学习经验的读者。学完后，你应能解释一次 GRPO step 的每条数据从哪里
来、为什么需要同题多次采样、Reward 和 Advantage 如何进入 Loss，以及怎样判断训练真的
更新了参数。

## 1. 前置条件与本章目标

先完成教程 01 和 03，确认两张 GPU、vLLM 环境和本地 Qwen 模型都能工作；完成教程 05
会更容易理解 LoRA 与 checkpoint，但不是阅读公式的硬前提。

本章只对小型数学任务做 4 步系统验收。它验证的是代码和数据流，不追求收敛成绩。

## 2. 为什么不是普通 SFT

SFT 每道题已经有标准 response，模型直接学习它。GRPO 先让当前模型自己生成多种答案，
再给每个答案打分。对同一个 prompt 采样 G 条 completion：

```text
prompt ─┬─ completion 1 ─ reward 1
        ├─ completion 2 ─ reward 2
        ├─ completion 3 ─ reward 3
        └─ completion 4 ─ reward 4
```

GRPO 不训练单独的 Critic。它用同组 reward 的相对位置构造 advantage：高于组均值为正，
低于组均值为负。因此 `num_generations` 必须至少为 2；本项目正式配置为 4。

## 3. 从 Reward 到 Advantage

打开一条数据：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
sed -n '1p' data/rl/math_grpo.jsonl
```

Reward plugin 输入包含 prompt、completion、expected answer。正式组合为：

```text
2.0 * exact_answer
+ 0.5 * strict_answer_format
+ 0.5 * numeric_proximity
+ 0.1 * concise_answer
```

每个 component 都写入 replay，而不是只保存总分。这样当总 reward 异常时，可以判断是
答案、格式还是长度规则造成。

假设同组 reward 是 `[0.6, 2.6, 0.6, 2.6]`，先减均值，再除组标准差。归一化后的均值应
接近 0。若四个 reward 完全相同，则所有 advantage 都是 0；实现用 epsilon 防止除零。

运行单测：

```bash
python -m pytest tests/unit/test_grpo.py tests/unit/test_rewards.py -q
```

`test_grpo_clipped_loss_matches_scalar_reference` 用显式 Python 循环计算每个 token 的 clipped
objective；它与 vectorized 实现互相独立。

## 4. GRPO Loss 的直觉

生成 completion 时记录 old policy 的 token log probability；训练时再用当前 policy 计算
同一 token 的 log probability。两者比值为：

```text
ratio = exp(current_logp - old_logp)
```

正 advantage 希望 ratio 增大，负 advantage 希望 ratio 减小。Clip 将 ratio 限制在
`[1-epsilon, 1+epsilon]` 附近，避免一步更新太猛。可选 reverse KL 项限制当前 policy 偏离
reference policy。Prompt token 和 padding 不计入 Loss，只有 completion mask 为 1 的 token
参与平均。

## 5. 一次 step 的完整数据流

```text
读取 2 个 prompts
  → vLLM 每题生成 4 条 completion
  → Reward plugins 逐条打分
  → 组内归一化 advantage
  → Transformers policy 重算 log-prob
  → GRPO loss.backward()
  → AdamW 更新 LoRA
  → 合并 LoRA 到完整 HF weights
  → 转换为 vLLM packed parameter 名称
  → 同步并直接读取 receiver hash
  → policy version +1、reset cache
  → 保存 adapter/optimizer/RNG/policy checkpoint
```

Replay 文件保存 rollout token ids，而不是以后重新 tokenize 文本。重新 tokenize 可能因空格、
special token 或 tokenizer 版本产生不同边界，导致 old log-prob 与实际采样不对应。

## 6. 启动 Split vLLM 服务

终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
  CUDA_VISIBLE_DEVICES=1 \
  NCCL_P2P_DISABLE=1 \
  ../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_rl_split_server.yaml
```

这里的物理 GPU1 在进程内部编号为 `cuda:0`。`NCCL_P2P_DISABLE=1` 来自 M0 的本机实测，
不是所有机器的通用建议。等待 `/health` 返回 200：

```bash
curl --noproxy '*' http://127.0.0.1:8251/health
```

## 7. 运行第一步 Split GRPO

终端 B：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
  CUDA_VISIBLE_DEVICES=0 \
  NCCL_P2P_DISABLE=1 \
  ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --algorithm grpo \
  --config configs/rl/qwen_grpo_split.yaml \
  --max-steps 1
```

成功不是只看 exit code。结果 JSON 必须同时满足：

- `initial_hash_match=true`；
- step 1 的 `expected_receiver_hash.sha256 == receiver_hash.sha256`；
- `policy_version=1` 且 `cache_salt` 非空；
- `prefix_reset_count=1`；
- checkpoint 目录存在且 bytes 大于 0。

## 8. 从 checkpoint 恢复到 step 4

```bash
env -u LD_LIBRARY_PATH \
  CUDA_VISIBLE_DEVICES=0 \
  NCCL_P2P_DISABLE=1 \
  ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --algorithm grpo \
  --config configs/rl/qwen_grpo_split.yaml \
  --resume-from outputs/m4/qwen-grpo-split/step-000001 \
  --max-steps 4
```

恢复时会先重建相同 base model 和 LoRA 结构，再加载 adapter、optimizer、RNG 与 policy state。
`resume_audit.hash_match` 不为 true 时程序必须停止。Replay 文件也带 step/policy 字段，不能把
恢复前的 samples 悄悄当成新版本样本。

## 9. 如何读正式结果

```bash
python scripts/render_m4_report.py
python - <<'PY'
import json
from pathlib import Path
d = json.loads(Path('benchmarks/processed/m4_rl_system_summary.json').read_text())
print(d['correctness'])
print(d['split']['steps'])
PY
```

正式 reward mean 为 1.85、3.10、3.0375、1.4833。step 4 回落是重要事实：小 batch、题目
变化和高学习率下 reward 方差很大。不能截掉 step 4 后声称单调上升。固定 probe 从 ` 5`
变为 `<answer>5</answer>`，说明 step 1 后格式行为可见变化，但不能替代完整评测集。

## 10. 常见失败定位

### 根 Python 报 `No module named vllm`

必须使用 `../.venv-vllm/bin/python`。不要把 root Torch 和 vLLM venv 混在同一进程。

### localhost 请求返回 502

环境可能导出了 HTTP proxy。手工测试用 `curl --noproxy '*'`；KVForge 控制面内部使用空
ProxyHandler，并把 localhost 加入 `NO_PROXY/no_proxy`。

### BF16 activation 与 FP32 LoRA dtype 不同

Forward 必须进入 CUDA BF16 autocast。不要直接把 LoRA 参数永久 cast 为 BF16；optimizer
通常应保留 FP32 master parameters。

### Reward 全相同

先打开 replay 看每个 reward component，再检查答案解析、XML 标签和 expected answer。
这是数据/Reward 问题，不应先改 optimizer。

## 11. 实验记录模板

```text
date:
git_commit:
model_snapshot:
config:
start_step / end_step:
receiver_hash_match:
resume_hash_match:
policy_versions:
cache_salts:
reward_mean_per_step:
rollout_tokens_per_s:
weight_transfer_s:
unexpected_warning_or_failure:
claim_boundary:
```

## 12. 练习与验收问题

1. 手算 reward `[0.6, 2.6, 0.6, 2.6]` 的均值和归一化 advantage。
2. 把 `num_generations` 改成 1，确认配置/算法拒绝执行并解释原因。
3. 找出 replay 中 step 1 的 8 条 completion，分别统计 exact 与 strict format 成功数。
4. 解释为什么“receiver hash 一致”比“接口返回 200”更强。
5. 解释为什么 4 步 reward 曲线不能证明收敛。
