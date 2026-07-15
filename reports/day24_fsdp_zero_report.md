# Day 24 FSDP / ZeRO / 显存优化报告

记录日期：2026-07-15  
主机：`pisces4`  
GPU：2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition  
软件：Python 3.13.13、PyTorch 2.11.0+cu130、CUDA 13.0

## 1. 实验范围

完成 DDP、FSDP FULL_SHARD、FSDP + activation checkpointing、FSDP bf16 mixed precision 和 sharded checkpoint/resume 对比。

DeepSpeed 未安装，因此本报告解释 ZeRO-1/2/3 的机制，但不伪造 DeepSpeed benchmark。所有有效多卡实验使用 `NCCL_P2P_DISABLE=1`。

## 2. 正式配置

| 项目 | 值 |
| --- | --- |
| 模型 | medium Mini GPT |
| 参数量 | 25,613,312 |
| layers / heads / hidden | 8 / 8 / 512 |
| sequence length | 256 |
| per-rank / global batch | 8 / 16 |
| precision | bf16 |
| steps | 110，前 10 warmup |
| world size | 2 |

## 3. DDP 与 FSDP

| 配置 | 参数 bytes/rank | Adam state/rank | Peak allocated/rank | Step | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDP | 97.71 MiB | 195.42 MiB | 790.03 MiB | 11.857 ms | 345,463 |
| FSDP FULL_SHARD | 48.85 MiB | 97.71 MiB | 502.82 MiB | 18.471 ms | 221,754 |

FSDP 每 rank 参数和 optimizer state 都约减半，说明 FULL_SHARD 的常驻状态分片真实生效。Peak allocated 下降约 36.4%，而非恰好 50%，因为 activation、临时 all-gather buffer、CUDA workspace 和 allocator cache 并不都按 world size 分片。

FSDP 吞吐比 DDP 低约 35.8%。当前 P2P 被禁用，block 级参数 all-gather / gradient reduce-scatter 经 SHM transport，通信成本明显。

## 4. Activation checkpointing

| 配置 | Peak allocated/rank | Peak reserved/rank | Step | Tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FSDP | 502.82 MiB | 676.00 MiB | 18.471 ms | 221,754 |
| FSDP + activation checkpoint | 289.08 MiB | 434.00 MiB | 22.588 ms | 181,336 |

相对纯 FSDP：

- peak allocated 再下降约 42.5%；
- 吞吐下降约 18.2%；
- loss 轨迹一致，说明重算没有改变训练语义。

## 5. Sharded checkpoint / resume

medium、seq=128、per-rank batch=4：

```text
checkpoint size: 308,925,721 bytes (294.61 MiB)
saved completed_steps: 5
resumed_from_step: 5
new completed_steps: 7
loss after resume: 5.0926
```

checkpoint 同时保存 model shards、optimizer shards 和 completed step。恢复使用 DCP `load` 后调用 `set_state_dict`，不是只加载模型权重。

## 6. ZeRO 对照

| Stage | 分片内容 | 与本实验关系 |
| --- | --- | --- |
| ZeRO-1 | optimizer | 只解决 Adam state 副本 |
| ZeRO-2 | optimizer + gradient | 进一步降低 backward 常驻状态 |
| ZeRO-3 | optimizer + gradient + parameter | 与 FSDP FULL_SHARD 核心目标一致 |

## 7. 最大模型规模说明

本项目当前三个 preset 中最大的 `medium`（25.61M 参数）已完成 DDP、FSDP 和 checkpointing 实测。它不是 96 GiB GPU 的物理极限；本阶段以机制和可复现比较为目标，不通过故意 OOM 猜测极限，也不声称未测量的最大规模。

## 8. 真实问题与版本注意事项

1. 当前 NCCL P2P/CUMEM 路径超时，FSDP 多次 collectives 放大了 fallback 的性能代价。
2. PyTorch 2.11 FSDP1 sharded state dict 发出 ShardedTensor → DTensor FutureWarning；未来升级需要验证 FSDP2/DCP。
3. checkpoint resume 新进程的首 step 包含初始化成本，因此 resume 冒烟数据不用于正式吞吐比较。

## 9. 阶段验收

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| FSDP 运行 | 完成 | 双卡 FULL_SHARD 110-step 实测 |
| 解释 FSDP 节省显存 | 完成 | 参数/Adam state 每 rank 减半 |
| ZeRO-1/2/3 | 完成 | 机制表与教程 |
| DDP/FSDP 显存和速度 | 完成 | `ddp_vs_fsdp_memory.csv` |
| Activation checkpointing | 完成 | 显存 -42.5%，吞吐 -18.2% |
| Sharded checkpoint/resume | 完成 | medium step 5 → 7 |

## 10. 下一步

阶段 4 研究 tensor/pipeline parallel 与 TorchTitan/Megatron 的并行维度；继续复用同一模型与测量字段，避免把不同 workload 的数据直接比较。
