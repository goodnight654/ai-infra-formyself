# Day 17 DDP / NCCL 双卡训练报告

记录日期：2026-07-15  
主机：`pisces4`  
GPU：2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition  
软件：Python 3.13.13、PyTorch 2.11.0+cu130、CUDA 13.0、NCCL 2.28.9

## 1. 实验目标与约束

目标：用同一 Mini GPT 比较 1 GPU 与 2 GPU DDP 的吞吐、step time、显存、GPU utilization 和 all-reduce 占比。

已知约束：默认 NCCL P2P/CUMEM 在当前主机第一次 all-reduce 超时。本报告的有效数据全部明确设置：

```bash
NCCL_P2P_DISABLE=1
```

因此结果代表 SHM fallback 路径，不代表修复 P2P 后的最佳性能。

## 2. 配置

| 项目 | 值 |
| --- | --- |
| 模型 | small Mini GPT，3,323,392 参数 |
| precision | bf16 autocast |
| sequence length | 128 |
| optimizer | AdamW |
| steps | 210，前 10 warmup |
| per-rank batch | 8（1 vs 2 GPU 比较） |
| accumulation | 1 |
| timing | 各 rank 平均值的 MAX |
| seed | 42，数据 seed 加 rank 偏移 |

## 3. 1 GPU 与 2 GPU

| GPU 数 | Global batch | Step time | Global tokens/s | GPU util | Peak allocated / rank |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 5.111 ms | 200,341 | 14.8% | 123.18 MiB |
| 2 | 16 | 5.678 ms | 360,688 | 23.0% | 123.18 MiB |

```text
speedup = 360688 / 200341 = 1.80x
scaling efficiency = 360688 / (2 × 200341) = 90.0%
```

两卡每 step 处理的 token 翻倍，但 step time 从 5.111 ms 增至 5.678 ms；增加部分来自 gradient synchronization、进程协调和 SHM transport。

GPU utilization 是 `torch.cuda.utilization()` 的周期采样值。小模型 step 极短，采样窗口会平滑峰值，因此只适合比较本轮配置，不应当视为精细 kernel occupancy。

## 4. 双卡 batch scaling

| Per-rank batch | Global batch | Step time | Global tokens/s | GPU util | Peak allocated / rank |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 5.060 ms | 202,383 | 25.7% | 96.05 MiB |
| 8 | 16 | 5.678 ms | 360,688 | 23.0% | 123.18 MiB |
| 16 | 32 | 5.644 ms | 725,727 | 33.8% | 169.94 MiB |
| 32 | 64 | 5.579 ms | 1,468,243 | 34.3% | 255.20 MiB |

更大 batch 提高矩阵计算效率并摊薄固定通信开销，但 activation 显存增长。由于 synthetic 任务很快收敛，不同 global batch 的最终 loss 不能作为通用优化结论。

## 5. All-reduce profiler

短 profiler run 采集 5 个 active steps。过滤高层重复别名，只统计实际 CUDA kernels：

| Rank | AllReduce kernel | 全部实际 CUDA kernels | 通信 kernel 占比 |
| ---: | ---: | ---: | ---: |
| 0 | 3.606 ms | 8.114 ms | 44.4% |
| 1 | 12.459 ms | 17.064 ms | 73.0% |

合并两 rank 的 kernel-time 比例约为 63.8%。rank 间差异表明同步通信存在等待/不均衡。profiler 会显著扰动短 step，因此正式吞吐采用未开启 profiler 的 210-step benchmark。

## 6. 已定位问题

### 问题 1：默认 NCCL 路径超时

阶段 0 已记录：process group 初始化成功，第一次 ALLREDUCE 在 P2P/CUMEM 路径 watchdog timeout。使用 `NCCL_P2P_DISABLE=1` 后完成。这是环境/transport 问题，不是 DDP 模型代码错误。

### 问题 2：脚本直接执行无法导入包

`torchrun training/ddp_train.py` 把 `training/` 放在 `sys.path[0]`，导致 `from training...` 失败。代码现在同时支持 package import 和 direct-script import，教程命令已实测。

### 问题 3：Profiler 通信事件重复计数

同一次 all-reduce 会同时出现 `record_param_comms`、`c10d::allreduce_`、`nccl:all_reduce` 和底层 NCCL kernel。最终只统计 `ncclDevKernel_AllReduce`，避免重复。

## 7. 阶段验收

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| torchrun 双卡启动 | 完成 | 双进程 NCCL 训练真实运行 |
| rank/local_rank/world_size | 完成 | 代码与教程 |
| gradient all-reduce 原理 | 完成 | DDP 教程与 profiler |
| 单卡/双卡吞吐 | 完成 | 1.80× speedup、90.0% efficiency |
| 分析非线性 scaling | 完成 | 通信占比与 step time |
| 定位 NCCL/torchrun 问题 | 完成 | P2P 超时、导入路径、profiler 去重 |
| DDP benchmark 报告 | 完成 | 本文件 |

## 8. 下一步

进入阶段 3：在同一模型上实现 FSDP，并与 DDP 对比每卡参数/optimizer state/peak memory；同时保留 `NCCL_P2P_DISABLE=1` 作为当前主机的显式 transport 条件。
