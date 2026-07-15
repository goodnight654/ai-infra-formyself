# 教程 07：权重同步、Sleep Mode 与 Policy-Versioned KV Cache

本章解决在线 RL 最容易被忽略的正确性问题：trainer 更新了 policy 后，rollout engine 必须
真正收到新权重，而且旧 policy 的 KV Cache 不能被新 policy 复用。

## 1. 为什么 KV Cache 会“过期”

Transformer 的 K/V 由输入 token 和模型权重共同计算。Prompt token 完全相同，但权重从
W0 更新成 W1 后，旧 K/V 不再代表新 policy。若只换权重、不隔离缓存，系统可能生成一半
来自旧 policy、另一半来自新 policy 的结果。

普通 serving 权重长期不变，这个问题不明显；在线 RL 每个 optimizer step 都可能发生。

## 2. KVForge 的四重保护

每次成功更新同时记录：

```text
policy_version
weight_hash
cache_salt
last_sync_step
```

保护顺序为：

1. trainer 合并 LoRA 并计算预期完整权重 hash；
2. vLLM 接收权重；
3. 直接从 vLLM worker 读取参数并计算 receiver hash；
4. 两个 hash 相同后才提交新 policy version；
5. 新 version 产生新 cache salt；
6. 显式 reset Prefix Cache；
7. 下一批 rollout 携带新 salt。

任一同步阶段失败，tentative policy state 回滚。不能出现“版本已加一，但 worker 仍是旧权重”。

## 3. 为什么需要 canonical parameter mapping

Hugging Face Qwen 把 Q/K/V 和 gate/up 保存为不同参数；vLLM 为 kernel 效率将它们 packed：

```text
q_proj + k_proj + v_proj → qkv_proj
gate_proj + up_proj      → gate_up_proj
```

同步前必须把合并后的 LoRA 权重映射成 vLLM 的物理 parameter 名和切片。正式 payload 是
170 tensors、988,065,536 bytes。单元测试用小 tensor 检查 packing 顺序：

```bash
python -m pytest tests/unit/test_rl_weight_sync.py -q
```

## 4. Split 与 Colocate

### Split / NCCL

```text
GPU0 trainer ── NCCL payload ──> GPU1 vLLM
```

两个进程占不同 GPU，适合模型能分别放入单卡的场景。当前机器无 NVLink，正式配置使用
M0 验证过的 `NCCL_P2P_DISABLE=1` PCIe 稳定回退。

### Colocate / CUDA IPC

```text
GPU0 trainer + GPU0 vLLM（两个进程，分阶段驻留）
```

同一 GPU 不能同时无界占用 weights、KV、activation 与 optimizer state，所以先 Sleep，再只
唤醒 weights 接收 IPC，最后唤醒 KV。CUDA IPC 共享 GPU memory handle，不能跨不同物理 GPU
当作普通 socket 使用。

## 5. 运行 Colocate

终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
  CUDA_VISIBLE_DEVICES=0 \
  ../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_rl_colocate_server.yaml
```

终端 B：

```bash
env -u LD_LIBRARY_PATH \
  CUDA_VISIBLE_DEVICES=0 \
  ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --algorithm grpo \
  --config configs/rl/qwen_grpo_colocate.yaml \
  --max-steps 1
```

vLLM 0.25.1 的 IPC engine 模块需要 Ray；本项目只在隔离 `.venv-vllm` 安装 Ray 2.56.0。
若报 `No module named ray`，不要安装到根环境，先确认执行器路径。

## 6. 理解 packed buffer

配置 `transfer_buffer_mib: 64` 只是目标值。Qwen embedding tensor 实际为 272,269,312 bytes，
一个 tensor 不能放进 64 MiB buffer。KVForge 计算：

```text
effective_buffer = max(configured_buffer, largest_physical_tensor)
```

正式 artifact 同时记录三者。若你换模型后 largest tensor 更大，显存峰值也会变化；不能把
64 MiB 写死成真实占用。

## 7. Sleep Level 1 与 2

- Level 1：权重 offload 到 CPU，KV Cache 丢弃；wake 后恢复 weights/KV。
- Level 2：权重和 KV 都丢弃；可以只 wake weights，更新完成后再 wake KV。

运行独立探针：

```bash
../.venv-vllm/bin/python scripts/run_m4_sleep_probe.py \
  --url http://127.0.0.1:8252 \
  --physical-gpu 0 \
  --output artifacts/m4_sleep_probe.json
```

当前正式样本：

| 阶段 | GPU used memory |
| --- | ---: |
| Ready before | 12,863 MiB |
| Level 1 sleeping | 807 MiB |
| Level 1 ready | 12,341 MiB |
| Level 2 sleeping | 807 MiB |
| Level 2 weights only | 1,827 MiB |
| Level 2 ready | 12,341 MiB |

Level 1/2 都释放 12,056 MiB。Level 2 partial wake 表明接收权重时无需先分配完整 KV。不同
机器、模型、allocator 与后台进程会改变绝对值，必须现场重测。

## 8. 如何验证没有旧 KV 复用

打开最终 policy state：

```bash
jq . artifacts/m4_split_policy_state.json
```

正式 Split 运行应看到 version 4、step 4 和非空 weight hash/salt。再检查四个 step：

```bash
jq '[.steps[] | {step, policy: .policy.policy_version,
  salt: .policy.cache_salt, reset_s: .lifecycle.reset_prefix_cache_s}]' \
  artifacts/m4/qwen-grpo-split-start000001-end000004.json
```

注意续跑 artifact 只有 step 2–4；step 1 在第一个 artifact。最终 summary 已把它们合并并
断言 versions 是 `[1,2,3,4]`、salt 数量为 4、reset 总数为 4。

## 9. 为什么 IPC 本轮更慢

正式结果中 Split NCCL payload 平均约 44.8 ms，Colocate IPC 约 960 ms。这里比较的是两个
完整系统路径，不是纯 microbenchmark：IPC 路径包含 vLLM HTTP 控制、handle 序列化和较大
packed buffer，placement 也不同。因此正确表述是“当前实现的 IPC 路径更慢”，不能写成
“CUDA IPC 普遍比 NCCL 慢”。M5 会把 restart/reload 加入同一生命周期表。

## 10. 故障注入思维

可以在开发环境验证回滚，但不要破坏正式 artifact：

1. 把 IPC buffer 逻辑临时改小，预期在 payload 前失败；
2. 让 receiver hash 返回错误，预期 policy version 不递增；
3. 让 reset endpoint 失败，预期不进入 resume；
4. 重启后从 checkpoint 恢复，预期 trainable/policy hash 相同。

正式失败记录在 `artifacts/m4_environment_boundary_failure.json`。每条都写明是否发生了 state
mutation，避免只保留最终成功日志。

## 11. 实验记录模板

```text
placement:
trainer_gpu / rollout_gpu:
backend:
payload_tensor_count / bytes:
expected_hash:
receiver_hash:
transfer_s:
pause / sleep / wake / reset / resume s:
policy_before / policy_after:
cache_salt_before / after:
device_memory_by_stage:
rollback_observed_on_failure:
```

## 12. 练习与验收问题

1. 解释相同 token prefix 为什么在 W0 和 W1 下不能共用 KV。
2. 找出 Qwen 的 q/k/v packing 顺序，并用单元测试中的小 tensor 手算。
3. 计算 Sleep Level 2 从 ready 到 sleeping 的释放量。
4. 解释“逻辑 policy version 正确，但 receiver hash 错误”为什么仍是失败。
5. 设计一个不会污染正式 checkpoint 的 receiver-hash 故障注入测试。
