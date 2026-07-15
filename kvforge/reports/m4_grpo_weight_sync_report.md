# M4 GRPO 与权重同步实验报告

生成日期：2026-07-15

正式汇总：`benchmarks/processed/m4_rl_system_summary.json`

训练实现 commit：`02b646fc1314617b69d122555cef0302a2a07691`

## 1. 结论

M4 已实现并真实运行 `kvforge rl --algorithm grpo`。闭环包括 vLLM 多样本 Rollout、
可组合 Reward、Group-normalized Advantage、clipped GRPO + reverse KL、LoRA 更新、
Checkpoint Resume、NCCL/CUDA IPC 权重传输、vLLM Sleep/Wake、Policy Version、
`cache_salt` 与 Prefix Cache Reset。

| 验收项 | Split | Colocate | 结果 |
| --- | ---: | ---: | --- |
| 正式 optimizer steps | 4 | 1 | 闭环通过 |
| 权重负载 | 170 tensors / 988,065,536 bytes | 相同 | 真实完整模型权重 |
| sender/receiver hash | 每次完全一致 | 完全一致 | 通过 |
| 同步传输时间 | 平均约 44.8 ms，NCCL | 960.0 ms，CUDA IPC | 本实现实测 |
| Rollout | 平均约 333.6 token/s | 165.9 token/s | workload 很小 |
| 固定探针 step 0 → 1 | `" 5"` → XML 格式答案 | 同样变化 | 新权重实际生效 |
| Policy/Cache | v0 → v4，4 个唯一 salt，reset 4 次 | v0 → v1 | 版本隔离通过 |
| Resume | step 1 → 4，trainable hash 相同 | 未做续跑 | Split 通过 |

![M4 GRPO 与权重同步](../figures/m4_grpo_weight_sync.png)

“新 Policy 生成结果发生预期变化”在这里有两层证据：先直接从 vLLM Worker 读取接收后
的 170 个 canonical parameters 并与 trainer 侧哈希比较；再对固定 prompt 做生成探针。
不能只凭输出文字变化推断权重正确，也不能只凭 HTTP 200 推断 payload 已写入。

## 2. GRPO 数值路径

每步从 2 个 prompt 各采样 4 条 completion。Reward 由 exact answer、严格 XML 格式、
数值接近度和简洁度组合；每个 component 和总分逐条写入 replay JSONL。组内优势按

```text
advantage = (reward - group_mean) / (group_std + epsilon)
```

归一化，常数 reward 组不会产生 NaN。Loss 使用 clipped importance ratio，并可加
non-negative reverse-KL penalty。单元测试用独立 Python scalar loop 逐 token 计算参考值，
避免“待测实现调用自身”造成循环证明。

没有把 TRL 安装进正式运行时：截至本次运行，TRL 文档列出的 vLLM 兼容范围为
0.13–0.23，而本项目已固定 vLLM 0.25.1。为做一次参考对照而降级 vLLM 会破坏已验证的
M1–M4 API 与环境；因此采用独立标量参考，并在 `artifacts/m4_environment.json` 显式记录
这一边界。

## 3. Split：NCCL 权重同步与恢复

Split 将 trainer 固定在 GPU0，vLLM 固定在 GPU1。每次更新执行：pause → start transfer →
发送权重 → finish transfer → direct receiver hash → policy version commit → reset prefix cache →
resume。

四步 reward mean 为 1.85、3.10、3.0375、1.4833；它不是单调曲线。这里只有 16 条小型
数学数据、每步 8 个 samples，且学习率 0.002 很高，因此结论是“系统更新闭环可运行和审计”，
不是“模型已经收敛”或“质量稳定提升”。

step 1 checkpoint 为 6,609,583 bytes。正式续跑重新加载 adapter、optimizer、RNG、replay
位置和 policy state；保存/恢复 trainable hash 相同，再从 step 2 继续到 step 4。最终 policy
version 为 4，每个 version 使用不同 cache salt，四次更新各 reset 一次 Prefix Cache。

## 4. Colocate：CUDA IPC 与 Sleep Mode

当前 0.5B 模型能够在同一张 GPU 上让 trainer 和 vLLM 以独立进程分阶段复用。Colocate
每步使用 Sleep level 2：pause 后丢弃 vLLM weights/KV，trainer 更新并合并 LoRA，然后只
唤醒 weights 接收 IPC payload，reset cache，最后唤醒 KV 并 resume。

配置的 packed buffer 是 64 MiB，但 embedding tensor 为 272,269,312 bytes；实现把 effective
buffer 自动提高到最大物理 tensor 大小并把三者写入 artifact。若静默分块或截断，receiver
hash 就无法通过。

本轮 IPC 传输约 960 ms，明显慢于 Split NCCL 的约 45 ms。这不是“IPC 天生更慢”：当前
vLLM IPC HTTP 路径需要序列化/传递大 tensor handle，并且本 workload、进程放置和实现与
NCCL 不同。报告只陈述此机器此实现的实测，不外推普遍排序。

独立 Sleep probe 的 GPU 总显存样本为：ready 12,863 MiB，Level 1/2 sleeping 都为 807 MiB，
即释放 12,056 MiB；Level 2 只唤醒 weights 后为 1,827 MiB。Level 2 的 sleep、weights wake、
KV wake 分别约 39.9、11.6、31.4 ms。第一次 Level 1 sleep 为 608.9 ms，包含首轮路径成本。

训练进程的 PyTorch peak allocated 不包含另一个 vLLM 进程，不能与 NVML 的整卡 used
memory混为一谈。进程退出时出现 PyTorch CUDA IPC producer teardown warning；同步 endpoint
已经 finish，且 direct receiver hash 在退出前完全一致，所以它是当前 vLLM/PyTorch 的清理
告警，不是数据失败。

## 5. Policy-Versioned Cache 正确性

M4 正式成功路径中，版本、权重和 cache 都一致。随后在 M5 的事务审计中发现原实现会先把
tentative version 写盘、失败后再回滚，存在极短的外部可观察窗口；现已改为内存 preview，
只有 receiver hash 和 reset 成功后才原子 commit。每个版本将 weight hash 和 version 编入
独立 `cache_salt`，并对 vLLM 执行显式 reset。这样同时具备：

1. 不同 policy 的 hash key 不同，不能跨版本命中；
2. 旧 block 被显式清理，不长期占用容量；
3. replay、checkpoint 和 artifact 都记录生成它们的 policy version；
4. receiver hash 证明 rollout engine 的物理权重与逻辑版本一致。

M4 覆盖 5 次正式更新，没有观察到跨版本复用；更长时间和故障注入将在 M5 E8 中继续做。

## 6. 真实失败与修复

`artifacts/m4_environment_boundary_failure.json` 保留六个真实边界：根 Python 无 vLLM、
loopback 被代理捕获、NCCL CUMEM/P2P crash、BF16/FP32 LoRA 无 autocast、IPC buffer 太小、
IPC 内部 requests 被代理捕获。所有失败都发生在 optimizer step 前，或触发了 policy rollback，
没有把失败样本混进正式结果。

正式环境把 Ray 2.56.0 只安装到既有 `.venv-vllm`；这是因为 vLLM 0.25.1 的 IPC engine
模块会无条件导入 Ray。根环境未被修改。

## 7. 证据边界

- 4 个 Split steps 和 1 个 Colocate step 足以验收系统闭环，不足以证明 GRPO 收敛。
- 固定探针只证明一次可见行为变化；不等于完整 benchmark accuracy 改善。
- NCCL 与 IPC 的 payload 相同，但 placement、生命周期和传输协议不同，不是纯单变量实验。
- Sleep probe 在服务空闲时采样；训练与服务同时峰值需用 M5 时间线进一步分析。
- M5 才会把 restart/reload、NCCL/IPC、Prefix Cache、FP8 KV 和 Chunked Prefill放进统一消融表。
