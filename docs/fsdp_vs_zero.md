# FSDP / ZeRO / Activation Checkpointing 教程

本教程对应阶段 3。代码使用 PyTorch 原生 FSDP FULL_SHARD；当前环境没有安装 DeepSpeed，因此不伪造 ZeRO benchmark，而是把 ZeRO 的分片层级与 FSDP 机制准确对应。

## 1. DDP 为什么仍可能 OOM

DDP 的每张 GPU 都保存完整：

```text
parameters + gradients + optimizer states
```

增加 GPU 数量提高吞吐，却不会降低这些状态的单卡副本大小。如果单个模型在一张卡上放不下，DDP 也无法启动。

## 2. ZeRO 三个阶段

| 技术 | optimizer state | gradients | parameters |
| --- | --- | --- | --- |
| DDP | 每卡完整 | 每卡完整 | 每卡完整 |
| ZeRO-1 | 分片 | 每卡完整 | 每卡完整 |
| ZeRO-2 | 分片 | 分片 | 每卡完整 |
| ZeRO-3 | 分片 | 分片 | 分片 |
| FSDP FULL_SHARD | 分片 | 分片 | 分片 |

ZeRO-3 与 FSDP FULL_SHARD 的共同核心是：常驻状态分片，需要计算某层时临时通信取得完整参数。

## 3. FSDP 一步训练发生什么

```text
参数平时按 rank 分片
→ forward 某个 FSDP unit 前 all-gather 完整参数
→ 完成该 unit 计算后释放非本地 shard
→ backward 时按需再次 all-gather
→ 梯度用 reduce-scatter 聚合并留下本 rank shard
→ optimizer 只更新本 rank 参数/状态 shard
```

因此 FSDP 降低常驻显存，但比 DDP 增加 all-gather / reduce-scatter，可能更慢。

## 4. 本项目的 wrap 策略

`training/fsdp_train.py` 使用 block 级 auto-wrap：

```python
wrap_policy = partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={Block},
)
model = FSDP(
    model,
    auto_wrap_policy=wrap_policy,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    use_orig_params=True,
    limit_all_gathers=True,
)
```

如果只在模型根部包一层 FSDP，forward 时可能一次 all-gather 整个模型，峰值仍很高。按 Transformer block 包装可以逐块 materialize 参数。

## 5. Mixed precision

bf16 配置：

```python
MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)
```

这控制 FSDP forward/backward 和通信的 dtype。optimizer state 仍保留足够精度。当前 Blackwell GPU 支持 bf16，因此阶段 3 使用 bf16 做公平对比。

## 6. Activation checkpointing

普通 autograd 保存 forward 中间 Tensor，backward 直接使用。Activation checkpointing 只保留边界输入，backward 时重新执行该 block 的 forward：

```text
更少 activation 显存
↔ 更多计算、更慢 step
```

本项目使用 non-reentrant checkpoint wrapper 包裹每个 `Block`。它与模型 checkpoint（保存到磁盘）不是一回事。

运行：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/fsdp_train.py \
  --model-size medium --precision bf16 \
  --seq-len 256 --batch-size 8 \
  --max-steps 110 --warmup-steps 10 \
  --activation-checkpointing
```

## 7. Sharded checkpoint

保存：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/fsdp_train.py \
  --model-size medium --precision bf16 --seq-len 128 --batch-size 4 \
  --max-steps 5 --warmup-steps 1 \
  --checkpoint benchmarks/checkpoints/fsdp_medium
```

恢复到 step 7：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/fsdp_train.py \
  --model-size medium --precision bf16 --seq-len 128 --batch-size 4 \
  --max-steps 7 --warmup-steps 1 \
  --resume benchmarks/checkpoints/fsdp_medium \
  --checkpoint benchmarks/checkpoints/fsdp_medium_resume
```

代码使用 `torch.distributed.checkpoint` 与 `get_state_dict/set_state_dict`，各 rank 保存自己的 model/optimizer shard。medium checkpoint 实测约 294.6 MiB，并成功从 step 5 恢复到 step 7。

PyTorch 2.11 对 FSDP1 的 ShardedTensor 路径发出迁移到 DTensor 的 FutureWarning。这不是本次保存失败，但升级 PyTorch 时应优先验证 FSDP2/DTensor checkpoint 兼容性。

## 8. 正式对比命令

```bash
python scripts/run_fsdp_benchmarks.py \
  --model-size medium --precision bf16 \
  --seq-len 256 --batch-size 8 \
  --max-steps 110 --warmup-steps 10 --seed 42
```

每个配置在独立的双进程作业中运行，生成：

- `benchmarks/ddp_vs_fsdp_memory.csv`
- `benchmarks/fsdp_activation_checkpointing.csv`

## 9. 本轮实际 trade-off

| 配置 | Peak allocated/rank | Step | Global tokens/s |
| --- | ---: | ---: | ---: |
| DDP bf16 | 790.03 MiB | 11.857 ms | 345,463 |
| FSDP bf16 | 502.82 MiB | 18.471 ms | 221,754 |
| FSDP bf16 + activation checkpoint | 289.08 MiB | 22.588 ms | 181,336 |

- FSDP 比 DDP 节省约 36.4% peak allocated，但吞吐降低约 35.8%。
- activation checkpointing 相对纯 FSDP 再节省约 42.5%，吞吐再降低约 18.2%。
- FSDP 每 rank 参数与 Adam state 都约为 DDP 的一半，符合 world_size=2 的 FULL_SHARD 预期。

## 10. CPU offload 适合什么时候

CPU offload 把参数或梯度状态搬到主存，可以让更大模型运行，但会引入 PCIe 传输并显著降低速度。它适合“首先要跑起来”的极限显存场景，不应默认用于吞吐 benchmark。本轮未开启，也未生成虚假性能数据。

## 11. 面试回答要点

**为什么 forward 前需要 all-gather？** 当前 rank 只持有参数 shard，完整层计算需要临时重建该层参数。

**为什么 backward 后 reduce-scatter？** 各 rank 的数据产生不同局部梯度，需要求和/平均，同时只保留本 rank 负责的梯度 shard。

**FSDP 为什么可能更慢？** 相比 DDP 增加参数 all-gather、梯度 reduce-scatter、频繁 materialize/free 和调度开销。

**activation checkpointing 何时适合？** activation 是主要显存瓶颈、计算资源尚有余量，并能接受重算时。
