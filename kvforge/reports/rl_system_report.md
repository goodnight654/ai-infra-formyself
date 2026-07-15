# KVForge 最终在线 RL 系统报告

生成日期：2026-07-15

M4 GRPO 实现 commit：`02b646fc1314617b69d122555cef0302a2a07691`

M5 Rollout/事务与消融实现 commit：`308c0d4d32a907bc33c3efdfbbe4f5d60469b39e`

## 1. 完整闭环

KVForge 的数学 GRPO Demo 已走通：vLLM 多样本 rollout → reward plugins → group advantage →
clipped GRPO/reverse KL → LoRA optimizer update → 完整 HF weights merge → vLLM canonical packing →
NCCL/IPC transfer → direct receiver hash → Policy Version/Cache Salt commit → Prefix Cache Reset →
下一轮 rollout。

系统不是只调用 `GRPOTrainer`。GRPO scalar reference、reward、replay、checkpoint、packed weight
mapping 和 transaction 都有独立测试；vLLM 只负责 rollout/serving 与实际 receiver weights。

## 2. Rollout 后端

E1 的 8 prompts × 4 generations workload 中，Transformers 为 447.93 token/s，vLLM 为
1,928.12 token/s，即 4.30×。必须并发提交不同 prompt groups 才能获得该结果；串行 HTTP
只有 310.78 token/s。KVForge 的并发实现仍按 prompt index 稳定排序输出，并用不同 seed
保持每个 GRPO group 可复现。

## 3. 权重同步正确性

正式 M4 共 5 次 optimizer updates（Split 4、Colocate 1）。每次都包含：

- 170 个 vLLM canonical tensors；
- 988,065,536 bytes payload；
- trainer expected hash 与 vLLM worker direct receiver hash 完全相同；
- Prefix Cache Reset 成功；
- Policy Version 和新的 `cache_salt` 可审计。

加上每次 invocation 的 initial receiver check，共 8 次 direct hash comparisons 全部通过。
固定 probe 在 step 0 → 1 从裸数字变成 `<answer>5</answer>`，证明更新后的物理权重进入生成路径。

## 4. Checkpoint Resume

Split 先训练到 step 1，保存 6,609,583-byte checkpoint，再恢复到 step 4。Checkpoint 保存
LoRA adapter、optimizer、RNG 和 policy state；恢复后的 trainable hash 与保存值相同，replay
截断到恢复 step，policy 从 v1 继续到 v4。

四步 reward mean 为 1.85、3.10、3.0375、1.4833。step 4 回落，因此结论是系统闭环与恢复
正确，不是模型质量已收敛。

## 5. E7：Split 与 Colocate

| Variant | Rollout token/s | Weight transfer | Lifecycle | Invocation wall |
| --- | ---: | ---: | ---: | ---: |
| Split + NCCL（4-step mean） | 333.33 | 44.77 ms | pause/reset/resume | 分步 artifact |
| Colocate + IPC + Sleep 2 | 165.90 | 960.00 ms | 119.03 ms | 3.250 s |
| Colocate + IPC + No Sleep | 250.65 | 898.39 ms | 37.24 ms | 2.893 s |

Colocate 两轮的 trainer peak allocated/reserved 均约 1.679/2.348 GiB；它不包含独立 vLLM
进程，不能当成整卡峰值。Split 在当前小模型、PCIe 主机上具有更高 rollout throughput 和远低
weight sync latency；Colocate 的价值是容量复用，而不是这轮时间更快。

![RL 生命周期](../figures/m5_rl_lifecycle.png)

## 6. Sleep Mode

独立 NVML probe：Ready 12,863 MiB，Level 1/2 sleeping 807 MiB，释放 12,056 MiB；Level 2
只唤醒 weights 后为 1,827 MiB。Level 2 的 sleep + wake weights + wake KV 为 82.97 ms；加上
pause/reset/resume，正式 Colocate lifecycle 为 119.03 ms，比 No-Sleep 的 37.24 ms 多
81.79 ms。

这是一笔明确的“80 ms 换约 12 GiB”交易。0.5B 在 96GB 卡上不需要它；当 trainer
activation/optimizer 与 vLLM KV 接近容量上限时，它能把 OOM 转化为可控切换成本。

## 7. E8：Restart/Reload 与 Live Sync

相同本地 checkpoint 进程重启 3 次，mean time-to-health 为 12.514 s，mean first result 为
12.684 s。相比：

- NCCL live transfer：44.77 ms，restart 慢 279.53×，live sync 节约约 99.64%；
- IPC live transfer：960.00 ms，restart 慢 13.04×，live sync 节约约 92.33%。

Restart 天然丢弃全部 KV，但付出完整 model load 和 engine init。Live Sync 不重启，因此必须
额外通过 receiver hash、cache salt 和显式 reset 保证正确性；只有比较时间而不比较 cache
语义是不完整的。

## 8. Policy transaction

M5 审计发现旧实现先写 tentative version，失败后 rollback，可能被外部读者短暂观察。当前
实现改成：

```text
preview(next policy)         # 只在内存
pause / optional sleep
transfer weights
verify direct receiver hash
reset prefix cache
atomic commit(policy JSON)
wake KV / resume
```

单元测试读取磁盘证明 preview 前后文件完全不变，commit 后才出现新 version。若 commit 后的
wake/resume 失败，系统进入 FAILED 并恢复旧逻辑 state；此时 worker 已是新物理权重，必须先
人工恢复/重启，不能继续 rollout。

## 9. Policy-Versioned Cache 的验收范围

正式 Split v0 → v4 产生 4 个不同 cache salts，reset 4 次；Colocate v0 → v1 也完成 hash/reset。
M2 还独立证明：相同 token prefix 在旧 salt 命中后，新 salt 第一次请求为 cold，第二次才 hot；
显式 reset 后再次 cold。

因此“所有被测试的更新都消除了旧 policy KV 的复用”可以成立；“任何未来并发、崩溃和硬件
故障下绝对不可能复用”不能由有限实验证明。生产扩展还需要 in-flight abort、并发 reader
线性化和 crash-recovery fault injection。

## 10. 环境边界

- 根 Python 无 vLLM；正式运行统一使用 `.venv-vllm`。
- 本机 NCCL external transfer 继续使用 M0 验证的 `NCCL_P2P_DISABLE=1`。
- Ray 2.56.0 仅安装在 vLLM 隔离环境，用于 IPC engine import。
- TRL 文档兼容范围未覆盖本地 vLLM 0.25.1，因此未降级运行时；GRPO 用独立 scalar reference。
- 六个 M4 和一个 M5 真实失败均保留 mutation boundary，不混入成功样本。
