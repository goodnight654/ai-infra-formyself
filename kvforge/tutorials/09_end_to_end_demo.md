# 教程 09：从空终端复现完整 KVForge 数学 GRPO Demo

本章是项目总复现入口。你不需要预先理解所有实现，但必须按顺序验证环境、服务、训练、
权重同步、缓存版本和最终报告。每一步都给出“成功长什么样”和“失败先看哪里”。

## 1. 你最终会看到什么

```text
双 GPU / NCCL 基线
  → vLLM Split 服务（GPU1）
  → GRPO Trainer（GPU0）
  → 2 prompts × 4 completions
  → Reward / Advantage / LoRA update
  → NCCL full-weight transfer
  → direct receiver hash
  → Policy Version + Cache Salt + Reset
  → checkpoint
  → resume 到 step 4
  → M5 报告与 Grafana
```

正式 Demo 使用 0.5B 模型，目标是让零基础读者在合理时间内看完整系统，不是追求数学榜单。

## 2. 目录与分支

```bash
cd /home/wenlong/llmads/infra-formyself
git branch --show-current
git log --oneline -8
```

预期分支：`codex/kvforge-rl-vllm`。项目目录是 `kvforge/`，原来的 Stage-0 文件没有被塞进
新目录或覆盖。

```bash
cd kvforge
pwd
```

后续命令都从这里执行。

## 3. 理解两个 Python

```text
/opt/conda/bin/python                root：测试、Matplotlib、部分 PyTorch 工具
../.venv-vllm/bin/python             vLLM 0.25.1、Torch 2.11 CUDA 12.9、PyArrow、Ray
```

检查：

```bash
python -V
../.venv-vllm/bin/python - <<'PY'
import torch, vllm, transformers, ray
print(torch.__version__, torch.version.cuda)
print(vllm.__version__, transformers.__version__, ray.__version__)
PY
```

不要把 `../.venv-vllm/bin/python` 做 `realpath` 后再执行；venv entry path 本身决定 site-packages。

## 4. 检查 GPU 与孤儿进程

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
ss -ltnp | rg ':8251|:8252|:8253|:826[0-4]' || true
```

正式机器应有两张 RTX PRO 6000 Blackwell，拓扑为 PHB/PCIe、无 NVLink。开始前不应有属于旧
KVForge run 的 vLLM/trainer。若有，不要盲目杀所有 Python；先对应 PID 与本轮 log。

## 5. 运行 CPU 单元测试

```bash
python -m pytest tests -q
```

预期 52 passed。它验证 schema、KV math、router、policy transaction、GRPO scalar reference、
reward、checkpoint、weight packing、mixed workload 和 concurrent rollout ordering。

单元测试通过不代表 GPU 路径一定通过，但失败时应先修单元测试，不要直接开大实验。

## 6. 检查模型 snapshot

```bash
MODEL=../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
test -d "$MODEL"
python -m kvforge.cli.main model inspect \
  --model-path "$MODEL" \
  --kv-dtype bf16 \
  --available-kv-memory-gib 22.36 \
  --output /tmp/kvforge-model-check.json
jq '{parameter_count, kv_cache}' /tmp/kvforge-model-check.json
```

如果目录不存在，不要自动从公网换一个不同 revision；正式 config 绑定了 snapshot hash。

## 7. 先做 NCCL 小探针

本机的安全回退是 `NCCL_P2P_DISABLE=1`。当前 bounded probe 一次测试一个
collective，因此依次运行三次：

```bash
for collective in all_reduce all_gather broadcast; do
  env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/python scripts/run_nccl_probe.py \
    --probe-output "/tmp/kvforge-${collective}-probe.json" \
    --benchmark-output "/tmp/kvforge-${collective}-bench.json" \
    --p2p disabled \
    --collective "$collective" \
    --numel 1048576 \
    --timeout-sec 60
done
jq '{status, returncode, p2p_mode, benchmark_output_exists}' /tmp/kvforge-*-probe.json
```

三个 probe 的 `status` 都应为 `ok`，`returncode` 为 0，`p2p_mode` 为 `disabled`，
`benchmark_output_exists` 为 true。不要把 `--p2p disabled` 改为 `default` 后产生的 hang
当作 GRPO bug；
默认 P2P/CUMEM timeout 已在 M0 有独立证据。

## 8. 启动 Split Rollout 服务

终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
CUDA_VISIBLE_DEVICES=1 \
NCCL_P2P_DISABLE=1 \
../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_rl_split_server.yaml
```

等 10–20 秒。另一个终端检查：

```bash
curl --noproxy '*' -sS http://127.0.0.1:8251/health
```

若 502 而 log 已 ready，是 proxy；`--noproxy '*'` 可区分。若进程直接退出，先看：

```bash
tail -100 benchmarks/raw/server_logs/qwen-rl-split-server-single.log
```

## 9. 运行 step 1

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

第一次读输出不要只找 `loss`。必须检查：

```text
initial_hash_match = true
step.receiver_hash.sha256 = step.expected_receiver_hash.sha256
policy_version = 1
prefix_reset_count = 1
checkpoint_bytes > 0
```

结果文件：

```bash
jq '{initial_hash_match, probe_before, probe_after, policy, prefix_reset_count,
     checkpoint, step: (.steps[0] | {reward_mean, sync, lifecycle,
     expected_receiver_hash, receiver_hash})}' \
  artifacts/m4/qwen-grpo-split-start000000-end000001.json
```

注意：正式 artifact 已存在。自己复现会覆盖同名结果；学习时建议先复制正式文件到 `/tmp`，
或把 config 的 result/output/replay/policy 路径改到个人 scratch config，不要污染正式证据。

## 10. Resume 到 step 4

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

检查：

```bash
jq '{resume_audit, start_step, target_step, policy, prefix_reset_count,
     rewards: [.steps[].reward_mean]}' \
  artifacts/m4/qwen-grpo-split-start000001-end000004.json
```

`resume_audit.hash_match` 必须为 true，steps 应是 2、3、4。Reward 不要求单调；若你得到
与正式 run 不同的文本但 hash/replay/seed都正确，先检查 vLLM/Transformers版本和 sampling
generation config。

## 11. 停止 Split 服务

回到终端 A，按 Ctrl-C。验证端口和显存释放：

```bash
ss -ltnp | rg ':8251' || true
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
```

不要在服务仍运行时启动 Colocate 同 GPU 实验。

## 12. 可选：复现 Colocate + Sleep

终端 A：

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_rl_colocate_server.yaml
```

终端 B：

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 \
../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --algorithm grpo \
  --config configs/rl/qwen_grpo_colocate.yaml \
  --max-steps 1
```

IPC 使用 insecure serialization dev endpoint，只能绑定 localhost。看到 CUDA IPC producer
teardown warning 时，先看 `finish` 与 direct receiver hash 是否在退出前成功；不要只凭 warning
判定数据损坏。

## 13. 独立运行 Sleep Probe

Colocate 服务 ready 时：

```bash
../.venv-vllm/bin/python scripts/run_m4_sleep_probe.py \
  --url http://127.0.0.1:8252 \
  --physical-gpu 0 \
  --output /tmp/m4_sleep_probe_repro.json
jq . /tmp/m4_sleep_probe_repro.json
```

按 stage 检查 `is_sleeping` 和 memory；不能只比较开始/结束，因为 partial wake 的 weights-only
阶段是设计重点。

## 14. 重建报告而不重跑 GPU

正式 raw artifacts 已存在时：

```bash
python scripts/render_m4_report.py
python scripts/render_m5_reports.py
../.venv-vllm/bin/python scripts/write_m5_parquet.py
```

这三条只做验证、聚合和画图，不启动 vLLM。预期：

```text
results.parquet: 136 rows × 52 columns
raw_requests.jsonl: 1424 rows
figures/m5_*.png: 6 files
```

## 15. 读最终九个答案

```bash
less reports/ablation_report.md
```

不要只背数字。每个答案要能说出：

```text
模型 / GPU 拓扑 / workload / baseline / variant / metric / tradeoff / boundary
```

例如“DP 比 TP 快”必须补充“0.5B 单卡可放、PCIe/PHB、concurrency 32”；否则换 70B 或
NVLink 后结论可能反转。

## 16. 启动 Grafana 监控思路

Dashboard 文件：`dashboards/grafana/kvforge-overview.json`。先启动 DP Router，再让 Prometheus
抓 `http://127.0.0.1:8200/metrics`，最后导入 dashboard。

在进行 policy update 前后观察：

```text
Policy Version +1
Prefix Cache Resets +1
Queue Depth 不应永远卡住
Router Errors 不应增加
Prefix hit 在新 version 首次请求下降，再逐步升高
```

Dashboard 是 live 操作工具；正式结论仍来自有 commit/source 的离线 artifacts。

## 17. 全项目验收清单

- [ ] 当前分支正确，worktree 无不明用户修改；
- [ ] 52 unit tests 通过；
- [ ] 两 GPU 和 NCCL fallback 正常；
- [ ] Split 服务 health=200；
- [ ] initial receiver hash 匹配；
- [ ] 每步 transfer 后 receiver hash 匹配；
- [ ] Policy Version、salt、reset 次数正确；
- [ ] step 1 checkpoint 可恢复到 step 4；
- [ ] probe 有可见更新；
- [ ] reward 非单调事实保留；
- [ ] E1–E8 主表均存在；
- [ ] FP8 dynamic quality failure 没被删掉；
- [ ] Parquet/JSONL 行数和 schema metadata 正确；
- [ ] 三份 final reports、Grafana、六张 M5 figures 存在；
- [ ] 无遗留端口/GPU orphan。

## 18. 最常见的认知错误

1. HTTP 200 ≠ 权重写对；需要 direct receiver hash。
2. Version +1 ≠ cache 安全；需要 salt + reset +物理权重一致。
3. Cache hit 高 ≠ 系统更快；可能出现热点和 tail。
4. KV capacity 翻倍 ≠ 质量可接受；必须有 quality gate。
5. 单次快 ≠ 稳定快；需要完整 warmup 和 repetitions。
6. Reward 上升一次 ≠ RL 收敛；需要更长训练和独立 eval。
7. 一张进程显存表 ≠ 整卡峰值；PyTorch allocator 与 NVML scope 不同。

## 19. 你的下一步练习

1. 用 scratch config 把 GRPO learning rate 降到 `2e-4`，训练 20 steps，保留 eval set；
2. 为 Policy transaction 加 receiver-hash mismatch fault injection；
3. 把 W5 改成 Poisson arrivals 并比较 queue tail；
4. 在有真正 calibrated K/V scale 的 checkpoint 上重跑 E5；
5. 换一个单卡放不下的模型，验证 TP capacity boundary，而不是外推当前 0.5B。
