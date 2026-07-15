# 项目方案：KVForge

> 实施分支：`codex/kvforge-rl-vllm`。代码、实验、报告和零基础教程统一位于
> [`kvforge/`](kvforge/)，逐项验收状态见
> [`kvforge/PROJECT_STATUS.md`](kvforge/PROJECT_STATUS.md)。本文件继续作为项目范围与
> M0–M5 设计依据。

> **全文状态：继续开发中。** M0–M5 第一版主线已经验收，但设计章节、Stretch 和完整
> workload/观测矩阵尚未全部实现。逐条缺口、证据要求与实施顺序见
> [`kvforge/RL_VLLM_COMPLIANCE.md`](kvforge/RL_VLLM_COMPLIANCE.md)，不得再用“主线完成”
> 代替“本文所有内容完成”。

**KVForge: 面向双 RTX PRO 6000 的 LLM 训练、推理与在线强化学习统一运行时**

一句话描述：

> 基于 PyTorch FSDP2 与 vLLM，开发面向单机双 GPU 的 LLM Post-Training Infra，统一支持 SFT、GRPO、离线推理和在线 Serving，并围绕 KV Cache 生命周期、双卡任务放置、权重同步和 Prefix-Aware Scheduling 进行系统优化与消融实验。

这里我先按 **2×RTX PRO 6000 Blackwell 96GB** 设计。该型号单卡有 96GB GDDR7 ECC、约 1.792TB/s 显存带宽；如果你的实际型号是 RTX 6000 Ada 48GB，整体架构不变，但模型规模和显存策略需要降一档。

---

## 一、项目最核心的技术故事

这个项目不应只是把 Transformers、TRL 和 vLLM 包一层 CLI，而应当围绕一个明确的系统问题展开：

> **在只有两张大显存专业卡的条件下，如何让训练、Rollout 和推理在不同阶段高效共享 GPU，并保证模型权重更新后不会错误复用旧策略生成的 KV Cache？**

建议把项目的核心创新点定为三个。

### 1. Hardware-Aware Placement

根据模型是否能放入单卡以及双卡互联拓扑，自动选择：

| 模式 | GPU 0 | GPU 1 | 适用场景 |
|---|---|---|---|
| Serve-DP | vLLM Replica 0 | vLLM Replica 1 | 模型单卡可放下，追求总吞吐 |
| Serve-TP | vLLM TP Rank 0 | vLLM TP Rank 1 | 模型或 KV Cache 单卡放不下 |
| RL-Split | Trainer | vLLM Rollout | 小中型模型，训练和生成并行 |
| RL-Colocate | FSDP2 Trainer + vLLM | FSDP2 Trainer + vLLM | 较大模型，生成与训练分阶段复用双卡 |
| Train-FSDP2 | FSDP Rank 0 | FSDP Rank 1 | 全参或 LoRA/QLoRA 训练 |

vLLM 原生支持 Tensor Parallel、Pipeline Parallel 和 Data Parallel，因此这些模式能够建立在稳定接口上，而不必重写分布式推理。

这里有一个非常值得做的实验：

- 模型能放进单卡时，比较 `TP=2` 和 `DP=2`。
- `TP=2` 会产生持续的卡间通信。
- `DP=2` 没有逐层 AllReduce，但每张卡都要保留完整权重。
- 如果双卡仅通过 PCIe 通信，DP 很可能在高并发吞吐上更有优势；如果模型单卡放不下，则必须使用 TP。

最终不能提前假设哪一个更好，而是根据实测建立一张“模型规模—请求并发—TP/DP 策略”的决策表。

第一阶段必须记录：

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi topo -p2p p
nvidia-smi topo -p2p n
```

并运行 `nccl-tests` 的 `all_reduce_perf`、`all_gather_perf` 和 `broadcast_perf`。NCCL 会根据 GPU 拓扑选择通信路径，官方也建议通过 `nvidia-smi topo -p2p` 检查 PCIe 和 NVLink 的 P2P 能力。

---

### 2. Policy-Versioned KV Cache

这是整个项目最适合写进简历的部分。

普通 Serving 中，模型权重基本不变；但在线 RL 中，Policy 每次 Optimizer Step 后都会更新。如果此时继续复用更新前生成的 KV Cache，就可能把旧模型状态用于新模型 Rollout。

你可以设计一个：

## `PolicyVersionedKVManager`

每个模型版本都有唯一的：

```text
policy_version = checkpoint_step / optimizer_step / weight_hash
```

生成请求时：

```python
cache_salt = f"policy-{policy_version}"
```

vLLM 的 Prefix Cache 使用基于 Token、父 Block Hash 和附加信息的哈希键；`cache_salt` 会被加入 Prefix Cache 哈希，从而隔离不同 Salt 的缓存。也就是说，旧 Policy 与新 Policy 即使输入 Token 完全相同，也不会共享 KV Block。

一次 RL 更新流程设计为：

```text
Generate Rollouts
       ↓
Pause vLLM Scheduler
       ↓
Drain / Abort In-flight Requests
       ↓
Increment policy_version
       ↓
Sleep or Release Old KV Cache
       ↓
NCCL / CUDA IPC Weight Transfer
       ↓
Reset Prefix Cache
       ↓
Wake KV Cache
       ↓
Resume Generation
```

vLLM 已经提供面向 RL 的四阶段权重传输协议：

```text
init_weight_transfer_engine
start_weight_update
update_weights
finish_weight_update
```

其中 NCCL 适合训练和推理分别位于不同 GPU，CUDA IPC 适合训练和推理位于同一组 GPU。

此外，vLLM 的 Sleep Mode 可以：

- Level 1：将权重 Offload 到 CPU，丢弃 KV Cache；
- Level 2：同时丢弃权重和 KV Cache；
- 只唤醒权重，完成权重更新后再分配 KV Cache。

这非常适合双卡场景下的 Colocate RL，可以避免 Trainer、旧权重和 KV Cache 同时驻留造成峰值 OOM。

这个模块需要验证三个方案：

1. 每次更新后重启 vLLM；
2. 不重启，只调用 Prefix Cache Reset；
3. `policy_version cache_salt + Reset + Weight Transfer`。

比较：

- 权重同步时间；
- KV Cache 清理时间；
- 首次 Rollout 冷启动时间；
- 峰值显存；
- 是否存在旧策略缓存误复用；
- 每个 RL Step 的总耗时。

---

### 3. Prefix-Aware 双实例路由

当模型能放入一张 PRO 6000 时，运行两个独立 vLLM 实例：

```text
                ┌─ GPU 0 / vLLM Replica 0
Client → Router ┤
                └─ GPU 1 / vLLM Replica 1
```

普通 Round-Robin 会把相同 System Prompt、工具定义或 RAG 模板随机打散到两张卡，降低每个实例的 Prefix Cache 命中率。

你可以实现三种路由策略：

```text
Round Robin
Least Queue
Prefix Affinity
```

`Prefix Affinity` 根据以下内容生成 Routing Key：

```python
routing_key = hash(
    policy_version,
    system_prompt_tokens,
    tool_schema_tokens,
    stable_prefix_tokens,
)
```

同一前缀尽量进入同一个 vLLM Replica，从而提高本地 Prefix Cache Hit Rate。

路由器还应避免某一个热门 Prefix 导致单卡过载，因此实际评分函数可以是：

```text
score =
    α × prefix_affinity
  - β × queue_length
  - γ × kv_cache_usage
  - δ × estimated_request_cost
```

其中 `estimated_request_cost` 可以根据输入长度、期望输出长度以及当前 Batch 状态估算。

vLLM 已经暴露 Prefix Cache Hit、Query Token、KV Cache Usage、Preemption、Recomputed Token 和 KV Block Eviction 等指标，因此可以直接验证路由策略是否真的改善了缓存局部性。

---

# 二、总体架构

```text
┌────────────────────────────── KVForge CLI ──────────────────────────────┐
│ kvforge serve | train | rl | bench | profile | report                  │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │ Runtime Orchestrator         │
                    │ GPU Placement / Process Life │
                    │ Config / Checkpoint / Resume │
                    └──────────────┬──────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
┌────────▼────────┐      ┌─────────▼─────────┐     ┌────────▼────────┐
│ Training Engine │      │ vLLM Engine       │     │ KV Control Plane│
│                 │      │                   │     │                 │
│ SFT             │      │ Offline Rollout   │     │ KV Budget       │
│ GRPO            │      │ OpenAI Serving    │     │ Prefix Router   │
│ FSDP2 / LoRA    │      │ TP / DP           │     │ Policy Version  │
│ Checkpointing   │      │ Weight Transfer   │     │ Cache Lifecycle │
└────────┬────────┘      └─────────┬─────────┘     └────────┬────────┘
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │ Benchmark & Observability   │
                    │ Prometheus / NVML / Profiler│
                    │ JSONL / Parquet / Reports   │
                    └─────────────────────────────┘
```

---

# 三、模块设计

## 1. Hardware Profiler

负责自动收集：

- GPU 型号、显存、Compute Capability；
- CUDA、Driver、PyTorch、vLLM、NCCL 版本；
- P2P、PCIe/NVLink 拓扑；
- NCCL Collective 带宽；
- CPU NUMA 和 GPU 亲和性；
- 系统内存、Pinned Memory；
- GPU 功耗、温度、时钟和是否出现降频。

输出：

```text
artifacts/hardware_manifest.json
artifacts/nccl_bandwidth.json
artifacts/environment.lock
```

双张 600W 版本的 PRO 6000 还应记录实际功率和温度，因为持续训练与 Serving 的散热状态不同，热降频会直接影响消融实验可信度。

---

## 2. Model Registry

用户给本地模型路径后，统一解析：

```yaml
model:
  path: /models/your-model
  tokenizer_path: /models/your-model
  trust_remote_code: false
  dtype: bfloat16
  max_model_len: 32768
```

自动提取：

- 层数；
- Hidden Size；
- Attention Head 数；
- KV Head 数；
- Head Dimension；
- Vocabulary Size；
- 模型参数量；
- GQA、MHA 或 MLA；
- 原始 Context Length；
- 是否支持 FP8、AWQ、GPTQ；
- 是否可由当前 vLLM 版本加载。

同时计算理论 KV Cache 占用：

```text
KV bytes per token
= 2 × num_layers × num_kv_heads × head_dim × bytes_per_element
```

其中前面的 `2` 分别代表 K 和 V。

再计算：

```text
Estimated KV Capacity
= Available KV Memory / KV Bytes Per Token
```

该估算值用于初始化：

- `gpu_memory_utilization`
- `max_num_seqs`
- `max_num_batched_tokens`
- `max_model_len`
- `kv_cache_dtype`

最终仍以 vLLM 实际 Profiling 结果修正。

---

## 3. Training Engine

MVP 不做预训练，聚焦 Post-Training：

### SFT

支持：

- 单卡；
- DDP；
- FSDP2；
- BF16 Mixed Precision；
- Gradient Accumulation；
- Activation Checkpointing；
- LoRA；
- QLoRA；
- Fused AdamW；
- `torch.compile` 可选；
- Sharded Checkpoint。

### GRPO

优先实现 GRPO，而不是完整 PPO，原因是：

- 不需要额外 Critic Model；
- 对双卡显存更友好；
- Rollout 部分能够明显体现 vLLM 加速；
- 便于使用数学 Exact Match、格式约束和代码单测作为 Reward。

框架接口：

```python
class RLAlgorithm:
    def generate_rollouts(…): …
    def compute_rewards(…): …
    def compute_advantages(…): …
    def compute_loss(…): …
    def update_policy(…): …
```

MVP 实现：

```text
SFTAlgorithm
GRPOAlgorithm
```

建议用 TRL 作为数值正确性对照，而不是直接把项目完全构建在 `GRPOTrainer` 上。随机小 Batch 上，自己实现的 GRPO Loss 应与参考实现做误差对比。

TRL 当前同时支持 vLLM Colocate 和独立 Server 两种模式，这也证明两种放置方式都是合理的实验对象：Colocate 节省设备数量但存在显存竞争，Server 模式则将训练与生成放到不同 GPU。

---

## 4. vLLM Rollout / Serving Engine

统一支持：

```text
Offline Batch Inference
Async Rollout Generation
OpenAI-Compatible Serving
```

运行模式：

```yaml
serve:
  parallel_mode: auto       # single / tp / dp
  tensor_parallel_size: 1
  data_parallel_size: 2
  enable_prefix_caching: true
  enable_chunked_prefill: true
  kv_cache_dtype: auto
  gpu_memory_utilization: 0.88
  max_num_seqs: 128
  max_num_batched_tokens: 8192
```

需要封装的控制接口：

```python
engine.pause()
engine.resume()
engine.sleep(level=2)
engine.wake_up(tags=["weights"])
engine.update_weights(…)
engine.reset_prefix_cache()
engine.wake_up(tags=["kv_cache"])
```

---

## 5. KV Control Plane

这是你的核心自研模块，分成四部分。

### `KVBudgetEstimator`

根据模型结构、精度、显存预算和工作负载，估算最大并发与 Token Capacity。

### `PolicyVersionManager`

维护：

```text
policy_version
weight_hash
cache_salt
last_sync_step
```

### `PrefixAffinityRouter`

在两个 DP Replica 间做 Prefix-Aware Routing。

### `KVAutoTuner`

自动尝试一组配置：

```text
gpu_memory_utilization
max_num_seqs
max_num_batched_tokens
block_size
kv_cache_dtype
chunked_prefill
prefix_caching
```

搜索目标可以是：

```text
maximize goodput
subject to:
    p95_TTFT <= SLO
    p95_ITL <= SLO
    OOM_count == 0
    request_error_rate == 0
```

---

# 四、重点优化项

## 推理侧核心优化

### Prefix Caching

适合：

- 相同 System Prompt；
- 相同工具 Schema；
- 多轮对话历史；
- RAG 固定模板；
- GRPO 中同一个 Prompt 生成多条 Completion。

vLLM 使用 Block Hash 复用完整 KV Block，因此实验数据必须控制“公共前缀比例”和“公共前缀长度”，而不是只做随机 Prompt。

### Chunked Prefill

重点调节：

```text
max_num_batched_tokens = 2048 / 4096 / 8192 / 16384
```

较小的 Token Budget 通常更偏向 Decode ITL，较大的 Budget 更有利于 Prefill 和 TTFT；不能只看总 Tokens/s。vLLM 当前的 V1 调度也会优先安排 Decode，再使用剩余 Token Budget 处理 Prefill。

### FP8 KV Cache

对比：

```text
BF16 KV Cache
FP8 KV Cache with default scale
FP8 KV Cache with calibrated scale
```

FP8 KV Cache 可以显著减少 KV 内存占用，从而支持更多并发 Token 或更长上下文，但必须额外进行质量验证，不能只比较速度。

质量指标包括：

- 固定 Sampling Seed 下输出一致率；
- Log Probability 差异；
- Perplexity；
- 数学 Exact Match；
- 长上下文 Needle/Retrieval 准确率。

### CUDA Graph / Compilation

比较：

```text
enforce_eager=True
Default CUDA Graph
vLLM Optimization Level O0 / O2 / O3
```

关注启动时间、首轮延迟和稳态吞吐的差异。

### Speculative Decoding

作为 Stretch Goal：

- 小 Draft Model；
- Target Model；
- 不同 Speculative Token 数；
- 低并发与高并发分别测试。

Speculative Decoding 更适合中低 QPS、偏内存带宽瓶颈的 Decode 场景，不应默认认为所有负载都会提升。

---

## 训练侧核心优化

对比：

```text
Single GPU
DDP
FSDP2
FSDP2 + Activation Checkpointing
FSDP2 + LoRA
FSDP2 + torch.compile
```

记录：

- Training Tokens/s；
- Step Time；
- Forward、Backward、Optimizer、Communication 时间；
- Peak Allocated/Reserved VRAM；
- NCCL 通信占比；
- GPU MFU 或至少 GPU Utilization；
- Checkpoint 保存与恢复时间。

---

## RL 系统侧核心优化

对比：

```text
Transformers generate
vLLM rollout
```

以及：

```text
Split: GPU0 Trainer + GPU1 vLLM
Colocate: 双卡 FSDP2 + 双卡 vLLM 分阶段执行
```

再比较：

```text
Checkpoint Reload
NCCL Weight Transfer
CUDA IPC Weight Transfer
```

和：

```text
No Sleep
Sleep Level 1
Sleep Level 2 + Partial Wake-up
```

核心指标：

- Rollout Tokens/s；
- 每个 RL Step 总耗时；
- Weight Sync Latency；
- Sleep/Wake Latency；
- Rollout、Training、Idle 时间比例；
- Peak VRAM；
- Reward / Accuracy；
- Policy Lag；
- Prefix Cache Hit Rate；
- Cache Reset 次数与代价。

---

# 五、消融实验矩阵

建议把主实验控制在以下八组，足以支撑一份完整项目报告。

| 实验组 | Baseline | Variants | 主要结论目标 |
|---|---|---|---|
| E1 推理后端 | Transformers Generate | vLLM | 验证 Continuous Batching/Paged KV 的收益 |
| E2 双卡策略 | 1 GPU | TP=2、DP=2 | 找出不同模型和并发下的策略边界 |
| E3 Prefix Cache | Off | On | 分析公共前缀长度与收益关系 |
| E4 路由策略 | Round-Robin | Least-Queue、Prefix-Affinity | 验证缓存局部性和负载均衡的权衡 |
| E5 KV 精度 | BF16 | FP8 Default、FP8 Calibrated | 容量、吞吐与质量权衡 |
| E6 Prefill 调度 | Chunked Prefill Off | 不同 Token Budget | TTFT、ITL 和吞吐权衡 |
| E7 RL Placement | Split | Colocate + Sleep | 显存、利用率和 Step Time 权衡 |
| E8 权重与缓存生命周期 | Reload + Restart | NCCL/IPC + Cache Versioning | 降低同步开销并保证 Cache 正确性 |

Stretch 实验：

| 实验组 | 对比 |
|---|---|
| E9 | 同步 GRPO vs 异步 Rollout |
| E10 | Prefix Cache only vs LMCache CPU Offload |
| E11 | 普通 Decode vs Speculative Decode |
| E12 | PyTorch GRPO Loss vs Triton Fused Loss |
| E13 | LoRA Adapter Sync vs Full Weight Sync |

vLLM 目前也提供 LMCache 集成，用于 KV Cache Offload、共享和 Disaggregated Prefill，可以作为后续扩展，但不建议第一版就加入主路径。

---

# 六、压测工作负载设计

不要只跑一个 ShareGPT Benchmark。需要同时有**可控合成负载**和**真实任务负载**。

## Synthetic Workloads

### W1：短对话

```text
Input: 128 / 512 tokens
Output: 128 tokens
Prefix sharing: 0%
```

测试纯 Decode 和小 Batch 延迟。

### W2：长 Prefill

```text
Input: 8K / 16K / 32K
Output: 128 tokens
Prefix sharing: 0%
```

测试 Chunked Prefill、TTFT 和长上下文容量。

### W3：共享 System Prompt / RAG

```text
Shared prefix: 2K / 8K / 16K
Variable suffix: 128 / 512
Output: 128
Prefix sharing: 25% / 50% / 75% / 100%
```

测试 Prefix Cache 和 Prefix-Affinity Router。

### W4：GRPO Rollout

```text
同一个 Prompt:
num_generations = 2 / 4 / 8 / 16
```

这是最能体现 RL 与 Prefix Cache 关系的负载。

### W5：混合流量

```text
50% short chat
30% long prompt
20% shared-prefix requests
```

测试真实调度下的尾延迟与缓存抖动。

---

## Serving 指标

vLLM Benchmark 原生支持：

- TTFT；
- TPOT；
- ITL；
- E2E Latency；
- Goodput；
- 吞吐和百分位延迟。

项目中至少保留：

```text
p50 / p95 / p99 TTFT
p50 / p95 / p99 ITL
p50 / p95 / p99 E2E
Requests/s
Input Tokens/s
Output Tokens/s
Total Tokens/s
Goodput under SLO
```

系统指标：

```text
GPU Utilization
SM Activity
HBM/GDDR Usage
Memory Bandwidth
Power
Temperature
NCCL Bandwidth
KV Cache Usage
Prefix Cache Hit Rate
Preemption Count
Recomputed Tokens
KV Block Idle Before Eviction
```

每个配置应：

1. 固定模型、数据、Seed 和 Sampling 参数；
2. 先 Warmup；
3. 至少重复多轮；
4. 报告均值、标准差或置信区间；
5. 保存原始请求级数据，而不只是最终表格；
6. 每次实验记录 Git Commit、Docker Image 和依赖版本。

---

# 七、模型规模策略

以 2×96GB 为假设，可以设计三个测试档位，但最终以你的实际模型结构为准。

## 小模型：7B–14B

主要展示：

- 单卡 Serving；
- DP=2 与 TP=2 对比；
- GPU0 Trainer + GPU1 Rollout；
- 全参 SFT 或 LoRA GRPO；
- 高频 Policy Weight Sync。

## 中模型：20B–40B

主要展示：

- 单卡 BF16 Serving 与双卡 TP Serving；
- 双卡 FSDP2；
- LoRA/QLoRA GRPO；
- Colocate + Sleep Mode；
- FP8 KV Cache。

## 大模型：60B–70B 级别

主要展示：

- TP=2 Serving；
- Quantized Weight；
- KV Cache Capacity；
- 长上下文和低并发；
- LoRA Post-Training。

第一版不建议把“70B 全参 GRPO”作为必须完成项。它容易让项目被显存和 Host RAM 限制拖住，而不是体现 Infra 设计能力。

---

# 八、演示任务选择

建议使用 **数学推理 GRPO** 作为最终 Demo：

```text
模型 → 多条推理 Completion
    → 格式 Reward
    → 最终答案 Exact Match Reward
    → GRPO Update
    → 权重同步到 vLLM
    → Policy Version 更新
    → KV Cache 隔离与清理
```

Reward 可以由以下部分组成：

```text
reward =
    1.0 × answer_correct
  + 0.2 × format_valid
  + 0.1 × reasoning_present
  - 0.1 × excessive_length
```

优势是：

- 不需要单独训练 Reward Model；
- Reward 可复现；
- 训练前后结果容易展示；
- 同一题生成多条 Completion，天然适合 Prefix Cache；
- 可以清楚区分“模型质量提升”和“Infra 性能提升”。

代码生成 + Unit Test Reward 也可以作为第二个 Reward Plugin。

---

# 九、实施里程碑

## M0：硬件与环境基线

交付：

- Hardware Manifest；
- GPU Topology；
- NCCL Benchmark；
- Docker/Conda 环境锁定；
- 一个小模型加载与双卡通信测试。

验收标准：

- 两张 GPU 均能单独运行；
- P2P 状态已记录；
- NCCL Collective 测试稳定；
- 无随机 OOM 和通信 Hang。

---

## M1：统一推理与压测框架

实现：

```text
kvforge serve
kvforge infer
kvforge bench
```

支持：

- 单卡；
- TP=2；
- DP=2；
- OpenAI API；
- vLLM Bench；
- NVML 采样；
- JSON/Parquet 结果输出。

验收：

- 同一模型可以一条配置切换 Single、TP 和 DP；
- 自动生成吞吐—延迟曲线。

---

## M2：KV Control Plane

实现：

- KV 容量估算；
- Prefix Cache；
- Prefix-Affinity Router；
- Policy Version；
- Cache Salt；
- Prefix Cache Reset；
- Prometheus 指标抓取；
- 缓存命中与 Eviction 报告。

验收：

- 共享前缀请求可以稳定命中；
- Policy 更新后旧版本 KV 不会被新版本复用；
- 能量化 Round-Robin 与 Prefix-Affinity 的差异。

---

## M3：训练框架

实现：

```text
kvforge train --algorithm sft
```

支持：

- 单卡；
- FSDP2；
- BF16；
- Activation Checkpointing；
- LoRA；
- Checkpoint Resume；
- Profiler。

验收：

- 单卡和双卡 Loss 数值一致；
- Checkpoint 可恢复；
- Training Tokens/s 和 Peak VRAM 可记录。

---

## M4：GRPO 与权重同步

实现：

```text
kvforge rl --algorithm grpo
```

支持：

- vLLM Rollout；
- Reward Plugins；
- Group Advantage；
- Split 模式；
- Colocate 模式；
- NCCL/IPC Weight Transfer；
- Sleep/Wake；
- Policy-Versioned Cache。

验收：

- 权重同步前后参数 Hash 一致；
- 新 Policy 生成结果发生预期变化；
- Cache 版本正确；
- 训练中断后可恢复。

---

## M5：完整消融与报告

最终产物：

```text
benchmarks/results.parquet
benchmarks/raw_requests.jsonl
reports/inference_report.md
reports/rl_system_report.md
reports/ablation_report.md
dashboards/grafana/
figures/
```

最终报告必须回答：

1. 模型在哪些情况下适合 TP=2，哪些适合 DP=2？
2. Prefix Cache 在多长公共前缀、多少并发下开始有效？
3. Prefix-Affinity 是否会造成热点和尾延迟问题？
4. FP8 KV 实际增加了多少可服务 Token？
5. Chunked Prefill 如何改变 TTFT 和 ITL？
6. Colocate 与 Split 哪个阶段利用率更高？
7. NCCL/IPC Weight Sync 相比 Reload 节约了多少时间？
8. Sleep Mode 节省了多少峰值显存，又增加了多少切换成本？
9. Policy-Versioned Cache 是否完全消除了旧权重 KV 误复用？

---

# 十、推荐代码目录

```text
kvforge/
├── configs/
│   ├── models/
│   ├── serve/
│   ├── train/
│   ├── rl/
│   └── benchmark/
├── kvforge/
│   ├── cli/
│   ├── runtime/
│   │   ├── orchestrator.py
│   │   ├── placement.py
│   │   └── process_manager.py
│   ├── hardware/
│   │   ├── topology.py
│   │   ├── nccl_bench.py
│   │   └── nvml_monitor.py
│   ├── models/
│   │   ├── registry.py
│   │   └── memory_estimator.py
│   ├── serve/
│   │   ├── vllm_engine.py
│   │   ├── router.py
│   │   └── api_server.py
│   ├── kv/
│   │   ├── budget.py
│   │   ├── prefix_router.py
│   │   ├── policy_version.py
│   │   └── lifecycle.py
│   ├── train/
│   │   ├── fsdp_engine.py
│   │   ├── sft.py
│   │   ├── checkpoint.py
│   │   └── profiler.py
│   ├── rl/
│   │   ├── grpo.py
│   │   ├── rollout_manager.py
│   │   ├── weight_sync.py
│   │   ├── replay_buffer.py
│   │   └── rewards/
│   ├── benchmark/
│   │   ├── workloads.py
│   │   ├── runner.py
│   │   ├── metrics.py
│   │   └── report.py
│   └── observability/
├── tests/
│   ├── correctness/
│   ├── distributed/
│   └── performance/
├── dashboards/
├── scripts/
└── reports/
```

---

# 十一、简历呈现方式

项目名可以写：

> **KVForge — Dual-GPU LLM Post-Training and Serving Runtime**

项目描述模板，数值必须等实际实验完成后再填：

> 面向双 NVIDIA RTX PRO 6000 开发单机 LLM Post-Training Infra，基于 PyTorch FSDP2 与 vLLM 统一支持 SFT、GRPO、离线推理及 OpenAI-Compatible Serving，并实现 Single/TP/DP、Trainer-Rollout Split 与 Colocate 等多种 GPU 放置策略。

> 设计 Policy-Versioned KV Cache 生命周期管理，在每轮 RL 权重更新中结合 `cache_salt`、Prefix Cache Reset、NCCL/CUDA IPC 权重同步和 vLLM Sleep Mode，避免新旧 Policy 间的 KV Cache 错误复用，将权重更新与引擎恢复开销由 `[A]` 降至 `[B]`。

> 实现 Prefix-Affinity 双实例路由器，综合 Prefix Hash、队列长度和 KV Cache 水位进行请求调度；在 `[公共前缀长度]`、`[并发]` 工作负载下将 Prefix Cache Hit Rate 从 `[X%]` 提升至 `[Y%]`，并将 `[TTFT/吞吐]` 改善 `[Z%]`。

> 搭建覆盖 TP/DP、BF16/FP8 KV Cache、Chunked Prefill、Prefix Caching、FSDP2、Sleep Mode 和 Weight Transfer 的自动化消融平台，采集 TTFT、ITL、Goodput、KV Eviction、Preemption、NCCL 通信和 GPU 功耗等指标，形成可复现实验报告。

---

## 最终建议

第一版应优先完成以下闭环：

```text
SFT
  ↓
vLLM GRPO Rollout
  ↓
Reward
  ↓
FSDP2 Update
  ↓
NCCL / IPC Weight Sync
  ↓
Policy-Versioned KV Cache Reset
  ↓
下一轮 Rollout
```

再围绕这个闭环完成：

```text
TP vs DP
Prefix Cache Off vs On
Round-Robin vs Prefix-Affinity
BF16 KV vs FP8 KV
Split vs Colocate
Reload vs Weight Transfer
Sleep Off vs On
```

这样项目既有完整功能，也有真正的系统设计、正确性问题、性能优化和实验分析，不会沦为简单调用开源库。

下一步直接读取**两张卡的准确型号、`nvidia-smi -L`、`nvidia-smi topo -m`、CPU/内存配置，以及准备测试的模型本地路径和模型规模** ，据此把这个方案进一步落成首版配置、运行流程和代码骨架。
