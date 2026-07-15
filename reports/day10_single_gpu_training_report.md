# Day 10 单卡 Mini GPT 训练报告

记录日期：2026-07-15  
主机：`pisces4`  
GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition  
软件：Python 3.13.13、PyTorch 2.11.0+cu130、CUDA 13.0

## 1. 实验目标

完成阶段 1 的单卡训练闭环：模型、autograd、AMP、gradient accumulation、AdamW、checkpoint/resume、显存统计和 profiler，并生成可复现 CSV。

本实验使用可学习的合成 next-token 任务，不评价语言质量。

## 2. 基准配置

| 项目 | 值 |
| --- | --- |
| 模型 | small Mini GPT |
| 参数量 | 3,323,392 |
| 层数 / heads / hidden | 4 / 4 / 256 |
| vocab / sequence length | 512 / 128 |
| optimizer | AdamW |
| steps | 110（前 10 预热） |
| seed | 42 |
| 数据 | 合成递增 token 序列 |

完整复现：

```bash
python scripts/run_single_gpu_benchmarks.py \
  --device cuda:0 --model-size small --seq-len 128 \
  --max-steps 110 --warmup-steps 10 --seed 42
```

## 3. FP32 / FP16 / BF16

固定 batch=8：

| 精度 | 平均 step | tokens/s | Peak allocated | 初始 loss | 最终 loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 3.920 ms | 261,257 | 131.18 MiB | 6.3050 | 0.1438 |
| fp16 | 4.296 ms | 238,385 | 109.18 MiB | 6.3050 | 0.1438 |
| bf16 | 4.142 ms | 247,244 | 109.18 MiB | 6.3049 | 0.1439 |

结论：

- 三种精度都稳定收敛。
- AMP 将 peak allocated 降低约 16.8%。
- 这个模型只有 3.32M 参数，矩阵太小；autocast/GradScaler 固定开销使 fp16/bf16 没有获得吞吐优势。该结论只适用于当前配置。
- bf16 比 fp16 稍快，并具有更大的指数范围，因此后续训练实验默认优先 bf16。

## 4. Batch sweep

固定 bf16：

| Batch | 平均 step | tokens/s | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4.345 ms | 117,829 | 83.37 MiB | 90.00 MiB |
| 8 | 4.163 ms | 245,980 | 109.18 MiB | 126.00 MiB |
| 16 | 4.252 ms | 481,707 | 154.81 MiB | 184.00 MiB |
| 32 | 4.643 ms | 882,258 | 241.33 MiB | 298.00 MiB |

batch 增大后单 step 时间只小幅增加，但每 step token 数线性增加，因此吞吐显著提升；代价是 activation 和 workspace 显存增长。

## 5. Checkpoint / resume 验证

GPU 冒烟先训练至 step 8，再从同一 checkpoint 恢复到 step 10：

```text
resumed_from_step = 8
final completed_steps = 10
loss: 6.2617 → 6.0959
```

首次恢复发现 CUDA RNG state 经 `map_location=cuda` 后不再是 CPU ByteTensor，导致 `set_rng_state_all` 报错。修复方式是在恢复 RNG 前对每个 state 显式 `.cpu()`。这是本阶段保留的真实失败与修复记录。

## 6. Profiler 结果

代表性 trace 使用短 schedule 采集。排除 `ProfilerStep*` 包装项后，主要 CUDA 活动包括：

- AdamW optimizer step；
- `aten::copy_` 与 autocast 相关转换；
- `aten::mm` / `aten::addmm` 矩阵乘；
- layer norm forward/backward；
- flash attention backward。

汇总表位于 `benchmarks/profiler/single_gpu/key_averages.txt`；Chrome trace 可由教程命令重新生成。

## 7. 阶段验收

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| Mini GPT 单卡训练 | 完成 | loss 从约 6.30 降至低于 0.4 |
| checkpoint 保存/恢复 | 完成 | GPU step 8 → 10；CPU 自动化测试 |
| fp32/fp16/bf16 比较 | 完成 | `single_gpu_amp_vs_fp32.csv` |
| batch/显存解释 | 完成 | `single_gpu_batch_sweep.csv`、显存文档 |
| Adam state 解释 | 完成 | 实测 25.36 MiB，约参数 bytes 的 2 倍 |
| torch.profiler | 完成 | key averages 与 trace |
| 正式训练报告 | 完成 | 本文件 |

## 8. 局限与下一步

- 本轮是 synthetic systems benchmark，不代表真实语料训练性能。
- 小模型无法充分体现 Tensor Core 的 AMP 优势；后续可用 medium preset 复测。
- 下一阶段在复用同一模型与指标格式的基础上实现 DDP，并比较 1 GPU 与 2 GPU scaling。
