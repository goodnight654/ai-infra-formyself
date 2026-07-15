# DDP / NCCL 教程与代码设计思路

本教程对应阶段 2。代码复用阶段 1 的 Mini GPT，通过 `torchrun` 启动“一张 GPU 一个进程”，使用 DistributedDataParallel 同步梯度。

## 1. 四个最重要的身份变量

假设一台机器启动两个进程：

```bash
torchrun --standalone --nproc_per_node=2 training/ddp_train.py ...
```

| 变量 | 含义 | 本机两进程取值 |
| --- | --- | --- |
| `RANK` | 全局进程编号 | 0、1 |
| `LOCAL_RANK` | 当前节点内进程编号 | 0、1 |
| `WORLD_SIZE` | 总进程数 | 2 |
| `MASTER_ADDR/PORT` | rendezvous 地址和端口 | `torchrun` 自动设置 |

代码必须先绑定本地 GPU，再初始化 process group：

```python
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group(backend="nccl")
model = DDP(model, device_ids=[local_rank])
```

只有 rank 0 写共享 CSV/JSON，避免多个进程同时覆盖文件。

## 2. DDP 的执行过程

```text
每个 rank 持有完整模型副本
→ 每卡读取不同的 local batch
→ 每卡独立 forward
→ backward 产生梯度 bucket
→ bucket ready 后 NCCL all-reduce
→ 每卡得到相同的平均梯度
→ 每卡执行相同 optimizer step
```

DDP 不会把模型拆到两张 GPU；每张卡仍保存完整参数、梯度和 optimizer state。它提供数据并行吞吐，不解决单卡放不下模型的问题，后者属于 FSDP/ZeRO。

## 3. Global batch

```text
global_batch = per_rank_micro_batch × world_size × accumulation_steps
```

例如 per-rank batch=4、2 GPU、accumulation=3：global batch=24。

如果比较 1 GPU 与 2 GPU 时保持每卡 batch 不变，global batch 会翻倍，这是 weak scaling。若希望训练语义完全一致，应把两卡的 per-rank batch 减半，保持 global batch 不变。

## 4. 梯度累积与 no_sync

如果 accumulation=4，却让每个 micro-step 都 all-reduce，会通信四次。正确做法：

```python
for micro_step in range(accumulation_steps):
    context = model.no_sync() if micro_step < accumulation_steps - 1 else nullcontext()
    with context:
        (loss / accumulation_steps).backward()
```

前三次只在本卡累积，最后一次 backward 才触发 DDP bucket all-reduce。

## 5. 为什么使用最慢 rank 计时

整个训练 step 的速度由最慢 rank 决定。每个 rank 计算本地平均 step time 后，本项目执行：

```python
dist.all_reduce(step_time, op=dist.ReduceOp.MAX)
global_tokens_per_second = global_tokens_per_step / max_step_time
```

若使用 rank 0 自己的时间，可能掩盖 straggler，导致吞吐虚高。

## 6. 运行命令

当前机器默认 NCCL P2P/CUMEM 路径曾在第一次 all-reduce 超时，因此基准显式使用已验证 fallback：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/ddp_train.py \
  --model-size small --precision bf16 \
  --seq-len 128 --batch-size 8 \
  --max-steps 110 --warmup-steps 10
```

完整 benchmark：

```bash
python scripts/run_ddp_benchmarks.py \
  --model-size small --precision bf16 --seq-len 128 \
  --max-steps 210 --warmup-steps 10 --seed 42
```

生成：

- `benchmarks/ddp_1gpu_vs_2gpu.csv`
- `benchmarks/ddp_batch_scaling.csv`

## 7. All-reduce profiler

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/ddp_train.py \
  --model-size small --precision bf16 --seq-len 128 --batch-size 8 \
  --max-steps 10 --warmup-steps 2 --profile \
  --profile-dir benchmarks/profiler/ddp
```

每个 rank 生成：

- `rankN_key_averages.txt`
- `rankN_comm_summary.json`
- 可重新生成但不进 Git 的 `rankN_trace.json`

通信占比定义为：

```text
NCCL AllReduce 实际 CUDA kernel 时间 / 所有实际 CUDA kernel 时间
```

必须排除 `record_param_comms`、`c10d::allreduce_`、`nccl:all_reduce` 等高层别名，否则同一次通信会重复计数。

## 8. 本轮 scaling 结论

相同 per-rank batch=8：

```text
1 GPU: 200,341 tokens/s
2 GPU: 360,688 tokens/s
speedup: 1.80x
scaling efficiency: 90.0%
```

没有达到 2×，因为两卡增加了 gradient bucket all-reduce、进程同步和调度开销。当前模型只有 3.32M 参数，而且 P2P 被禁用，通信相对计算的占比尤其高。

## 9. DDP 与 DataParallel

| DDP | DataParallel |
| --- | --- |
| 一 GPU 一进程 | 一个进程管理多 GPU |
| 各进程独立 Python interpreter | 主卡 scatter/gather |
| NCCL gradient all-reduce | 主卡通常更容易成为瓶颈 |
| 官方推荐的多 GPU 训练方式 | 适合简单原型，不适合作为本项目基准 |

## 10. NCCL / torchrun 排障顺序

1. 检查残留进程和 GPU 占用：`nvidia-smi`、`ps`。
2. 确认 `CUDA_VISIBLE_DEVICES` 数量与 `--nproc_per_node` 一致。
3. 使用 `NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL`。
4. 给 process group 设置有限 timeout，避免无限卡住。
5. 检查端口冲突；优先使用 `--standalone` 自动 rendezvous。
6. 先跑极小 tensor all-reduce，区分模型 bug 与 collective bug。
7. 当前机器可用 `NCCL_P2P_DISABLE=1` 验证 SHM fallback，但这不是最终性能修复。

常用变量：

- `NCCL_DEBUG=INFO`
- `NCCL_P2P_DISABLE=1`
- `NCCL_IB_DISABLE=1`
- `NCCL_SOCKET_IFNAME=...`
- `TORCH_DISTRIBUTED_DEBUG=DETAIL`
