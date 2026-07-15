# M3 训练框架实验报告

生成日期：2026-07-15

正式数据：`benchmarks/processed/m3_training_summary.json`

训练实现 commit：`5f3ff192570fa33d3d1db60a7839fcb52cbb6579`

## 1. 结论

M3 已实现并真实运行 `kvforge train --algorithm sft`，支持 Single GPU、PyTorch
FSDP2、BF16、Activation Checkpointing、原生 LoRA、Fused AdamW、分布式
Checkpoint Resume 和 Torch Profiler。

正式验收采用 Qwen2.5-0.5B、96 条确定性数学 SFT 数据、LoRA rank=8。Single 与
FSDP2 都先训练到 step 2，保存 checkpoint，再从 checkpoint 恢复到 step 4。

| 验收项 | Single | FSDP2 + AC | 结果 |
| --- | ---: | ---: | --- |
| 4-step Loss | 1.707088, 1.351999, 1.335329, 1.356576 | 完全相同 | max abs delta = 0 |
| 最终 Adapter Hash | `c02549fc...` | 与 Single 相同 | 通过 |
| Resume Hash | 保存前后相同 | 保存前后相同 | 通过 |
| 平均 unique token/s | 698.55 | 285.39 | 见数据语义说明 |
| 平均 compute token/s | 698.55 | 570.79 | FSDP 两 rank 都实际计算 |
| 每卡 peak allocated | 1.124 GiB | 1.045 GiB | FSDP2 较低 7.0% |
| 每卡 peak reserved | 1.287 GiB | 1.656 GiB | FSDP2 allocator reservation 更高 |
| Adapter checkpoint | 6.89 MiB | 7.41 MiB | 均为 trainable+optimizer |
| Resume load time | 0.103 s | 0.176 s | 正常 |

![M3 训练正确性](../figures/m3_training_correctness.png)

## 2. 为什么 Loss 可以精确比较

本阶段的目标是验收数值正确性，不是测 Data Parallel scaling。配置
`replicate_data_for_correctness: true` 让 FSDP2 两个 rank 接收与 Single 完全相同的
batch。这样 FSDP2 的 Reduce-Scatter/All-Gather 不会混入不同样本造成的 loss 差异。

四个 optimizer steps 的 Single/FSDP2 loss 差值均为 0，最终 540,672 个 LoRA
trainable parameters 的 SHA-256 也一致。这个结果证明当前 FSDP2 sharding、BF16
forward、FP32 gradient reduction、activation checkpoint recompute 和 optimizer update
在本 workload 上与单卡路径数值一致。

这不代表所有模型、sequence length 或 kernel 都 bitwise deterministic。Flash Attention
在 `warn_only=True` 下报告非确定性警告；扩大 workload 后必须重新设置容差并验证。

## 3. 实现范围

### 数据与 Loss Mask

`data/sft/math_train.jsonl` 有 96 条加减乘样本。编码时 Prompt label 全部设为 `-100`，
交叉熵只监督 Response。数据管道不依赖 `datasets`，每条 JSONL 都可人工审计。

### LoRA

在 24 层的 `q_proj` 和 `v_proj` 注入 LoRA，共替换 48 个 Linear，trainable 参数
540,672，占包含 Adapter 后总参数 494,573,440 的 0.1093%。`lora_B` 从 0 开始，
所以注入瞬间输出与 frozen base 精确相同。

### FSDP2

代码使用 `torch.distributed.fsdp.fully_shard`，逐层 shard 24 个 Qwen Decoder Layer，
再 shard root module；这是真正的 composable FSDP2，不是 DDP 或旧 FSDP1 包装器。
当前机器继续使用 M0 证实的 `NCCL_P2P_DISABLE=1` 稳定回退。

### Activation Checkpointing

FSDP2 配置对 Transformers 模型开启 non-reentrant gradient checkpointing。它在 backward
重新计算 forward activation，以计算换显存。Single formal 配置未开启，因此当前显存差异
同时包含 FSDP2 和 Activation Checkpointing 两个因素，不能当作单变量消融。

### Checkpoint

PyTorch Distributed Checkpoint 保存 trainable adapter 和 optimizer state，frozen base 从
原始 `model_path` 重新载入。首次 smoke 曾因 `strict=True` 要求 frozen keys 而失败；修正
为 adapter-only `strict=False` 后，又显式过滤 PyTorch 留下的 tied `lm_head.weight`，单卡
checkpoint 从约 279 MiB 降到 6.9 MiB。失败和修复保存在
`artifacts/m3_checkpoint_strict_failure.json`。

## 4. 性能和 Profiler 解读

Single 平均 unique throughput 为 698.55 token/s。FSDP2 因两个 rank 重复相同 batch，
unique throughput 为 285.39 token/s，compute throughput 为 570.79 token/s。该结果说明
0.5B LoRA correctness workload 下通信与重计算开销占主导，不支持“FSDP2 加速”的结论。

Profiler 在 FSDP2 两个 rank 中捕获 `ncclDevKernel_AllGather`、
`ncclDevKernel_ReduceScatter` 和 AllReduce。通信指标只加底层 `ncclDevKernel_*` 的 self
device time，排除了父级 c10d/FSDP event，避免重复计数。不同 CUDA streams 的 kernel
时间可能重叠，因此这个和也不是 wall-time 占比。

完整 Chrome trace 与可恢复 checkpoint 保存在被 Git 忽略的 `outputs/m3/`（本机约
45 MiB）；紧凑的 top-operator、峰值显存、命令和 hash 审计在 `artifacts/m3/` 与 processed
summary 中，可提交和复核。

## 5. 证据边界

- 只有 4 个 steps，Loss 第 4 步因样本变化略升；不声称模型质量已经收敛或提升。
- 数据复制模式用于数值一致性，不能用于 Data Parallel scaling 结论。
- FSDP2 与 Activation Checkpointing 同时打开，显存变化不是单变量因果结果。
- 0.5B LoRA 的 optimizer state 很小，不能外推全参 7B/14B checkpoint 时间。
- M4 才会验证 GRPO、vLLM rollout、真实 policy weight sync 和生成结果变化。
