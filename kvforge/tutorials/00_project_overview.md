# 第 0 章：从零认识 KVForge

## 0.1 这是什么项目

大语言模型系统通常被拆成三块：训练、生成和在线服务。SFT/GRPO 负责更新模型；
vLLM 负责高吞吐生成；Serving API 负责接收请求。拆开看每块都已有成熟开源框架，
但在只有两张 GPU 时，真正困难的是让它们安全、高效地共享资源。

KVForge 要回答一个具体问题：

> 当 Policy 在在线强化学习中不断更新时，怎样在两张 GPU 上安排 Trainer 和 vLLM，
> 快速同步新权重，同时保证新 Policy 绝不会复用旧 Policy 生成的 KV Cache？

这不是简单地给 Transformers、TRL 和 vLLM 包一层 CLI。项目要实现三项可独立验证的
系统能力：

1. **Hardware-Aware Placement**：根据模型大小、KV 容量、GPU 拓扑和并发选择
   Single、TP=2、DP=2、RL-Split 或 RL-Colocate。
2. **Policy-Versioned KV Cache**：每次 Policy 更新后更换版本盐、同步权重并清理
   缓存，阻断旧权重 KV 的错误复用。
3. **Prefix-Aware Routing**：模型能单卡部署时，把相同稳定前缀尽量路由到同一个
   vLLM Replica，同时用队列长度和 KV 水位避免热点。

## 0.2 为什么 KV Cache 会成为正确性问题

自回归生成一次只产生一个新 token。为了产生下一个 token，Attention 需要以前所有
token 的 Key 和 Value。如果每一步都重新计算全部历史，开销会不断增加，所以推理引擎
把历史 K/V 保存下来，这就是 KV Cache。

普通在线服务中权重长期不变，缓存复用通常只影响性能。但在线 RL 的权重每轮都可能
改变。旧权重算出的 K/V 并不等于新权重算出的 K/V。如果只看 prompt token 完全相同
就复用缓存，系统可能让“新 Policy”沿用“旧 Policy”的中间状态，这是正确性错误。

KVForge 为每个 Policy 保存：

```text
policy_version
weight_hash
cache_salt
last_sync_step
```

请求的 Prefix Cache Key 会包含 `cache_salt`。更新流程还要暂停调度、处理在途请求、
同步权重、重置 Prefix Cache，再恢复生成。最终通过故意构造相同 prompt 的测试证明，
版本更新前后不会错误命中。

## 0.3 两张 GPU 为什么仍需要放置策略

假设模型可以完整放进一张卡：

- TP=2 把每层计算拆到两张卡，每层都要通信；单请求可用更多总显存。
- DP=2 在每张卡各放一个完整副本，两个实例之间不做逐层 AllReduce；并发请求可分流，
  但权重会复制两份。

模型单卡放不下时，TP=2 是硬约束；模型能单卡放下时，DP=2 可能在高并发下更好，
但这取决于请求长度、GPU 互联与缓存命中。项目不会提前写死结论，而是通过同一模型、
同一 workload 的实测建立决策表。

在线 RL 还有两种放置：

- **Split**：GPU 0 训练，GPU 1 生成。两边可并行，但单边只有一张卡的容量。
- **Colocate**：训练和生成分阶段复用两张卡。容量更大，但必须管理 Sleep/Wake、
  权重和 KV 的驻留时机，避免峰值 OOM。

## 0.4 M0-M5 路线图

### M0：先认识机器

采集 GPU、CPU、NUMA、软件版本、P2P 拓扑与 NCCL 三种 collective。加载一个小模型，
证明基础环境可用。没有稳定 M0，后续性能差异无法解释。

### M1：统一推理与压测

实现 `serve`、`infer`、`bench`，让同一份配置切换 Single/TP/DP。保存请求级 TTFT、
ITL、E2E、吞吐、错误和 GPU 采样数据。

### M2：控制 KV 生命周期

实现 KV 容量估算、Policy Version、Prefix Router、Cache Reset 和指标采集。通过
Round-Robin、Least-Queue、Prefix-Affinity 对照证明路由收益与热点代价。

### M3：训练引擎

实现 SFT、FSDP2、BF16、Activation Checkpointing、LoRA、Checkpoint Resume 和
Profiler。单卡与双卡要有数值一致性测试，性能结果要保留峰值显存与通信时间。

### M4：GRPO 闭环

实现 vLLM rollout、Reward Plugin、Group Advantage、Policy Update、Weight Sync、
Sleep/Wake 和 Policy-Versioned Cache。参数 hash、缓存版本与中断恢复都要自动验证。

### M5：消融与报告

完成 TP/DP、Prefix Cache、路由、KV 精度、Chunked Prefill、Split/Colocate、
Reload/Weight Transfer、Sleep Off/On 八组主实验。所有结论从原始数据生成。

## 0.5 什么叫“完成”

以“实现 Prefix Router”为例，下面四个层级不能混淆：

1. 写出了 Python 类；
2. 单元测试验证相同前缀能映射到同一实例；
3. 两个真实 vLLM 实例成功接收路由请求；
4. 固定 workload 多轮实测，Prefix hit、TTFT 与热点指标支持结论。

只有第 4 层才能写性能结论。第 2 层只能说“路由逻辑通过 correctness”。项目状态表
必须写清当前处于哪一层。

## 0.6 原始数据为何重要

只保存“吞吐 10000 tok/s”无法回答：是否 warmup、请求是否失败、是否只跑一轮、
具体 commit 是什么、GPU 是否降频、输入输出长度是否一致。因此每次实验至少保存：

```text
run_id
timestamp
git_commit
config
model_path_or_id
dependency_versions
request-level latency and token counts
GPU/NVML samples
errors
aggregate statistics
```

图表和 Markdown 表格都是派生物。若聚合逻辑出错，应能从原始 JSONL/Parquet 重新生成。

## 0.7 第一次运行前检查

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
git branch --show-current
python --version
nvidia-smi -L
```

预期：

- 分支为 `codex/kvforge-rl-vllm`；
- Python 至少 3.10；
- `nvidia-smi -L` 显示两张 GPU。

若 GPU 数不是 2，不要继续照抄双卡命令。先在实验记录里写下实际硬件，再调整
`--nproc-per-node`、TP 和 DP 大小。

## 0.8 本章验收题

1. 为什么旧 Policy 的 KV Cache 不能直接给新 Policy 使用？
2. 模型能单卡放下时，TP=2 与 DP=2 的主要资源交换是什么？
3. 为什么单元测试通过不能证明 Prefix-Affinity 改善了真实 TTFT？
4. `benchmarks/raw/` 与报告表格中，哪个是原始证据？

能够用自己的话回答这四题，再进入第 1 章。

