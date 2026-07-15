
# AI Infra 训练与推理框架方向 60 天学习计划

> 目标：从 AI Infra 零基础出发，在 60 天内建立训练框架、推理框架、GPU 性能分析和工程项目能力，并在 9 月具备投递 AI Infra / ML Systems / LLM Inference / Distributed Training 实习的竞争力。

---

## 目录
* [AI Infra 训练与推理框架方向 60 天学习计划](#ai-infra-训练与推理框架方向-60-天学习计划)
* [1. 总体目标](#1-总体目标)
* [2. 目标岗位画像](#2-目标岗位画像)
* [3. 当前硬件资源与使用策略](#3-当前硬件资源与使用策略)
* [4. 60 天总路线](#4-60-天总路线)
* [5. 每日固定执行节奏](#5-每日固定执行节奏)
* [6. 阶段 0：仓库与实验规范建设 Day 1–3](#6-阶段-0仓库与实验规范建设-day-13)
* [7. 阶段 1：PyTorch 单卡训练基础 Day 4–10](#7-阶段-1pytorch-单卡训练基础-day-410)
* [8. 阶段 2：DDP / NCCL / 多 GPU 训练 Day 11–17](#8-阶段-2ddp--nccl--多-gpu-训练-day-1117)
* [9. 阶段 3：FSDP / ZeRO / 显存优化 Day 18–24](#9-阶段-3fsdp--zero--显存优化-day-1824)
* [10. 阶段 4：Megatron / TorchTitan / 并行训练 Day 25–31](#10-阶段-4megatron--torchtitan--并行训练-day-2531)
* [11. 阶段 5：vLLM 推理框架核心 Day 32–38](#11-阶段-5vllm-推理框架核心-day-3238)
* [12. 阶段 6：推理优化与多框架对比 Day 39–45](#12-阶段-6推理优化与多框架对比-day-3945)
* [13. 阶段 7：Triton Kernel 与 Profiling Day 46–52](#13-阶段-7triton-kernel-与-profiling-day-4652)
* [14. 阶段 8：项目整合、简历与投递 Day 53–60](#14-阶段-8项目整合简历与投递-day-5360)
* [14A. 扩展阶段 9：Kubernetes AI 资源编排 Day 61–70](#14a-扩展阶段-9kubernetes-ai-资源编排-day-6170)
* [14B. 扩展阶段 10：高级并行与推理调度 Day 71–75](#14b-扩展阶段-10高级并行与推理调度-day-7175)
* [15. 最终项目清单](#15-最终项目清单)
* [16. 每阶段验收总表](#16-每阶段验收总表)
* [17. 面试知识点清单](#17-面试知识点清单)
* [18. 简历项目表达模板](#18-简历项目表达模板)
* [19. 推荐仓库结构](#19-推荐仓库结构)
* [20. 每日实验记录模板](#20-每日实验记录模板)
* [21. 周报模板](#21-周报模板)
* [22. 9 月前最终验收标准](#22-9-月前最终验收标准)

---

## 1. 总体目标
本计划的核心目标不是泛泛学习 AI Infra，而是在 60 天内形成可以投递实习的工程能力和项目证据。
最终目标：

```text
掌握训练框架基础
+ 掌握推理框架基础
+ 理解 GPU / CUDA / NCCL / 显存 / profiling
+ 做出 2–3 个可展示项目
+ 形成 GitHub 仓库、benchmark 报告和简历 bullet
```

60 天后应具备以下能力：
1. 能解释 LLM 训练显存由哪些部分构成。
2. 能跑通 PyTorch 单卡训练、DDP、FSDP。
3. 能理解 ZeRO / FSDP 的参数、梯度、优化器状态分片机制。
4. 能使用 `torchrun`、NCCL、PyTorch profiler 做多 GPU 训练实验。
5. 能部署 vLLM 推理服务。
6. 能解释 prefill、decode、KV cache、PagedAttention、continuous batching。
7. 能完成推理 benchmark，记录 TTFT、ITL、tokens/s、p95 latency。
8. 能写至少一个 Triton kernel，并与 PyTorch baseline 做对比。
9. 能写出清晰的 README、实验报告和简历项目描述。
10. 能在 AI Infra 实习面试中讲清楚训练和推理系统的核心瓶颈。
11. 能设计 Kubernetes 上 CPU/GPU、共享存储、网络与镜像的资源编排和调度策略。

---

## 2. 目标岗位画像
主要目标岗位：

```text
AI Infrastructure Intern
ML Systems Intern
LLM Inference Intern
Distributed Training Intern
GPU Performance Intern
Deep Learning Systems Intern
Model Serving Intern
PyTorch Infrastructure Intern
```

岗位常见要求：

| 能力方向   | 具体要求                                            |
| ------ | ----------------------------------------------- |
| 深度学习框架 | PyTorch、autograd、AMP、checkpoint、profiler        |
| 分布式训练  | DDP、FSDP、ZeRO、tensor parallel、pipeline parallel |
| 通信库    | NCCL、all-reduce、all-gather、reduce-scatter       |
| 推理框架   | vLLM、SGLang、TensorRT-LLM、KV cache、batching      |
| GPU 性能 | CUDA 基础、Triton、Nsight、memory bandwidth、FLOPS    |
| 工程能力   | Linux、Docker、benchmark、日志、可复现实验                 |
| 项目表达   | GitHub、README、实验报告、简历 bullet、面试复盘               |

---

## 3. 当前硬件资源与使用策略
当前资源：

| 设备       |  数量 | 建议用途                                                 |
| -------- | --: | ---------------------------------------------------- |
| RTX 4090 |   1 | 单卡训练 debug、Triton kernel、vLLM 单卡推理、profiler 实验       |
| Pro6000  |   2 | DDP / FSDP / NCCL、多 GPU 推理、tensor parallel benchmark |

建议维护三个独立环境：

```text
ai-train     # PyTorch / DDP / FSDP / DeepSpeed / Megatron / TorchTitan
ai-infer     # vLLM / SGLang / TensorRT-LLM
ai-kernel    # Triton / CUDA / profiling / microbenchmark
```

硬件使用原则：
1. 4090 用于快速 debug。
2. Pro6000 ×2 用于最终 benchmark。
3. 所有实验必须记录 GPU 型号、显存、driver、CUDA、PyTorch、NCCL、vLLM 版本。
4. 不同实验不要混在同一个 conda 环境中。
5. 所有结果必须能复现，不能只保存截图。

---

## 4. 60 天总路线

```text
Day 1–3      实验环境、仓库结构、日志规范
Day 4–10     PyTorch 单卡训练基础
Day 11–17    DDP / NCCL / 多 GPU 训练
Day 18–24    FSDP / ZeRO / 显存优化
Day 25–31    Megatron / TorchTitan / 并行训练
Day 32–38    vLLM 推理框架核心
Day 39–45    推理优化与多框架对比
Day 46–52    Triton kernel 与 profiling
Day 53–60    项目整合、简历、面试、投递
Day 61–70    Kubernetes AI 资源编排与调度（扩展）
```

最终主线：

```text
训练系统：
PyTorch → DDP → NCCL → FSDP → ZeRO → Tensor Parallel
推理系统：
vLLM → KV cache → PagedAttention → Continuous Batching → TP → Benchmark
GPU 性能：
Profiler → Triton Kernel → Bottleneck Analysis
求职转化：
GitHub → README → Report → Resume → Mock Interview → 投递
```

---

## 5. 每日固定执行节奏
建议每天按照下面节奏执行：

| 时间    | 任务                       |
| ----- | ------------------------ |
| 1 小时  | 阅读官方文档、源码或论文             |
| 3 小时  | 写代码、跑实验、debug            |
| 1 小时  | benchmark、profiling、整理数据 |
| 30 分钟 | 写实验记录                    |
| 30 分钟 | 整理 README、简历 bullet、面试问题 |

每天必须完成：

```text
1. 至少一个 git commit
2. 至少一条实验记录
3. 至少一个明确的 bug / 结论 / benchmark 数据
4. 更新 progress.md
```

每周必须完成：

```text
1. 一个可运行 demo
2. 一个 benchmark CSV
3. 一篇 report.md
4. 一个面试问题总结文档
```

---

## 6. 阶段 0：仓库与实验规范建设 Day 1–3
### 6.1 阶段目标
建立完整的 AI Infra 学习仓库和实验记录体系。
这个阶段不要急着训练模型，重点是把后续 60 天的实验平台搭起来。

### 6.2 学习重点
* Linux GPU 环境检查
* CUDA / driver / PyTorch / NCCL 版本记录
* conda 环境隔离
* benchmark 日志规范
* GitHub 仓库结构
* 实验报告格式

### 6.3 实验任务
完成以下检查：

```bash
nvidia-smi
nvcc --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

记录：

```text
GPU 型号
GPU 数量
单卡显存
Driver 版本
CUDA 版本
PyTorch 版本
NCCL 版本
vLLM 版本
系统版本
Python 版本
```

建立仓库：

```text
ai-infra-60d/
training/
inference/
kernels/
benchmarks/
reports/
scripts/
docs/
progress.md
README.md
```

### 6.4 阶段验收
必须产出：

```text
README.md
progress.md
reports/day03_env_report.md
benchmarks/gpu_inventory.md
benchmarks/nccl_baseline.csv
```

验收标准：
* [x] GitHub 仓库已创建。
* [x] 三个 conda 环境已规划或创建。
* [ ] 能在 4090 上运行 PyTorch CUDA demo（当前主机无 4090，待换机验证）。
* [x] 能在 Pro6000 ×2 上运行双卡 PyTorch demo。
* [x] 已记录所有硬件和软件版本。
* [x] 已建立实验记录模板。

---

## 7. 阶段 1：PyTorch 单卡训练基础 Day 4–10
### 7.1 阶段目标
理解单卡训练框架的核心机制：

```text
forward
→ loss
→ backward
→ optimizer step
→ checkpoint
→ profiler
```

### 7.2 学习重点

| 模块                    | 需要掌握                                              |
| --------------------- | ------------------------------------------------- |
| PyTorch autograd      | 计算图、反向传播、梯度保存                                     |
| AMP                   | fp32、fp16、bf16、loss scaling                       |
| optimizer             | SGD、Adam、AdamW                                    |
| 显存组成                  | parameters、gradients、optimizer states、activations |
| gradient accumulation | 用小 micro batch 模拟大 batch                          |
| checkpoint            | 保存和恢复训练                                           |
| profiler              | 分析 operator 时间和显存                                 |

### 7.3 实验任务
实现一个 mini GPT 训练脚本：

```text
training/mini_gpt_train.py
```

功能要求：
* 支持命令行参数。
* 支持 fp32 / fp16 / bf16。
* 支持 gradient accumulation。
* 支持 checkpoint 保存。
* 支持从 checkpoint resume。
* 支持训练 loss logging。
* 支持 torch.profiler。
* 支持记录 GPU 显存峰值。
建议实验变量：

```text
batch_size = 4 / 8 / 16 / 32
precision = fp32 / fp16 / bf16
gradient_accumulation_steps = 1 / 2 / 4
model_size = small / medium
```

### 7.4 阶段验收
必须产出：

```text
training/mini_gpt_train.py
benchmarks/single_gpu_amp_vs_fp32.csv
benchmarks/single_gpu_batch_sweep.csv
reports/day10_single_gpu_training_report.md
docs/training_memory_breakdown.md
```

验收标准：
* [x] 能单卡训练一个 mini GPT。
* [x] 能保存和恢复 checkpoint。
* [x] 能比较 fp32、fp16、bf16 的速度和显存。
* [x] 能解释 batch size 为什么影响显存。
* [x] 能解释 Adam optimizer states 为什么占显存。
* [x] 能用 torch.profiler 找出耗时最高的 operator。
* [x] 能写出单卡训练报告。

### 7.5 必须掌握的面试问题
* 什么是 autograd？
* fp16 和 bf16 有什么区别？
* AMP 为什么能加速训练？
* gradient accumulation 的作用是什么？
* activation 为什么会占很多显存？
* optimizer states 为什么通常比模型参数还占显存？
* checkpoint 需要保存哪些内容？

---

## 8. 阶段 2：DDP / NCCL / 多 GPU 训练 Day 11–17
### 8.1 阶段目标
从单卡训练升级到多 GPU 训练，掌握 DDP 和 NCCL 的基本机制。

### 8.2 学习重点

| 模块             | 需要掌握                              |
| -------------- | --------------------------------- |
| torchrun       | rank、local_rank、world_size        |
| DDP            | 每卡一份模型，梯度 all-reduce              |
| NCCL           | GPU 间 collective communication    |
| all-reduce     | 聚合所有 GPU 梯度                       |
| all-gather     | 收集所有 GPU 的张量                      |
| reduce-scatter | 聚合后分发不同 shard                     |
| scaling        | 单卡 vs 双卡吞吐对比                      |
| debug          | NCCL 卡死、端口冲突、CUDA_VISIBLE_DEVICES |

### 8.3 实验任务
实现：

```text
training/ddp_train.py
```

实验配置：

```text
单卡训练
双卡 DDP 训练
不同 global batch size
不同 gradient accumulation
不同模型规模
```

记录指标：

```text
step time
tokens/s
GPU utilization
peak memory
all-reduce 时间占比
loss curve
```

### 8.4 阶段验收
必须产出：

```text
training/ddp_train.py
benchmarks/ddp_1gpu_vs_2gpu.csv
benchmarks/ddp_batch_scaling.csv
reports/day17_ddp_nccl_report.md
docs/ddp_nccl_notes.md
```

验收标准：
* [x] 能用 `torchrun` 启动双卡训练。
* [x] 能解释 rank、local_rank、world_size。
* [x] 能解释 DDP 为什么需要 all-reduce。
* [x] 能比较单卡和双卡的 tokens/s。
* [x] 能分析为什么双卡不一定是单卡 2 倍速度。
* [x] 能定位至少一个 NCCL / torchrun 相关问题。
* [x] 能输出 DDP benchmark 报告。

### 8.5 必须掌握的面试问题
* DDP 的基本原理是什么？
* DDP 和 DataParallel 有什么区别？
* all-reduce 在什么时候发生？
* 为什么通信会成为瓶颈？
* global batch size 怎么计算？
* 为什么 batch 太小时多卡加速不明显？
* NCCL 常见环境变量有哪些？
* 多卡训练卡死时应该如何 debug？

---

## 9. 阶段 3：FSDP / ZeRO / 显存优化 Day 18–24
### 9.1 阶段目标
理解大模型训练为什么不能只靠 DDP，以及 FSDP / ZeRO 如何节省显存。

### 9.2 学习重点

| 技术                       | 核心思想                                     |
| ------------------------ | ---------------------------------------- |
| DDP                      | 每卡完整复制参数、梯度、优化器状态                        |
| ZeRO-1                   | 分片 optimizer states                      |
| ZeRO-2                   | 分片 optimizer states 和 gradients          |
| ZeRO-3                   | 分片 parameters、gradients、optimizer states |
| FSDP                     | PyTorch 原生参数分片训练                         |
| activation checkpointing | 重算 activation，节省显存                       |
| CPU offload              | 把部分状态放到 CPU，降低显存但变慢                      |
| mixed precision          | 降低计算和显存压力                                |
| sharded checkpoint       | 多卡分片保存和恢复                                |

### 9.3 实验任务
实现：

```text
training/fsdp_train.py
```

对比：

```text
DDP
FSDP
FSDP + activation checkpointing
FSDP + mixed precision
可选：DeepSpeed ZeRO-2 / ZeRO-3
```

记录：

```text
最大可训练模型规模
峰值显存
tokens/s
step time
checkpoint 大小
resume 是否正常
```

### 9.4 阶段验收
必须产出：

```text
training/fsdp_train.py
benchmarks/ddp_vs_fsdp_memory.csv
benchmarks/fsdp_activation_checkpointing.csv
reports/day24_fsdp_zero_report.md
docs/fsdp_vs_zero.md
```

验收标准：
* [x] 能跑通 FSDP。
* [x] 能解释 FSDP 为什么比 DDP 省显存。
* [x] 能解释 ZeRO-1、ZeRO-2、ZeRO-3 的区别。
* [x] 能比较 DDP 和 FSDP 的显存占用。
* [x] 能比较 DDP 和 FSDP 的速度差异。
* [x] 能解释 activation checkpointing 为什么省显存但降低速度。
* [x] 能保存和恢复 FSDP checkpoint。

### 9.5 必须掌握的面试问题
* FSDP 的核心原理是什么？
* FSDP forward 前为什么需要 all-gather 参数？
* FSDP backward 后为什么需要 reduce-scatter 梯度？
* ZeRO-3 和 FSDP 有什么共同点？
* 为什么 FSDP 有时比 DDP 慢？
* activation checkpointing 适合什么场景？
* optimizer states 为什么需要分片？

---

## 10. 阶段 4：Megatron / TorchTitan / 并行训练 Day 25–31
### 10.1 阶段目标
理解更大规模 LLM 训练中的并行策略：

```text
Data Parallel
Tensor Parallel
Pipeline Parallel
Sequence / Context Parallel
```

### 10.2 学习重点

| 并行方式              | 说明                             |
| ----------------- | ------------------------------ |
| Data Parallel     | 不同 GPU 处理不同 batch              |
| Tensor Parallel   | 把矩阵乘法或 attention/MLP 权重切到多 GPU |
| Pipeline Parallel | 把模型不同层切到不同 GPU                 |
| Sequence Parallel | 把 sequence 维度切分                |
| Context Parallel  | 面向长上下文训练的 sequence/context 切分  |
| 3D Parallel       | DP + TP + PP 组合                |

### 10.3 实验任务
优先选择一个路线：

#### 路线 A：TorchTitan

```text
跑通 tiny Llama 配置
尝试 FSDP
尝试 tensor parallel
记录配置和结果
```

#### 路线 B：Megatron-LM

```text
跑通 tiny GPT
设置 tensor_model_parallel_size = 2
记录 TP=1 和 TP=2 对比
```

#### 路线 C：Toy Tensor Parallel

```text
自己实现一个 column parallel linear
自己实现一个 row parallel linear
用双卡验证输出正确性
```

### 10.4 阶段验收
必须产出：

```text
reports/day31_parallelism_report.md
benchmarks/tp1_vs_tp2_tiny_model.csv
docs/dp_tp_pp_cp_cheatsheet.md
```

验收标准：
* [x] 能解释 DP、TP、PP 的区别。
* [x] 能解释 tensor parallel 为什么需要通信。
* [x] 能跑通至少一个 tiny 并行训练实验。
* [x] 能说明 TP=2 相比 TP=1 的显存和速度变化。
* [x] 能画出 transformer block 在 tensor parallel 下的切分方式。
* [x] 能写出并行训练总结文档。

### 10.5 必须掌握的面试问题
* tensor parallel 是如何切 Linear 层的？
* column parallel 和 row parallel 有什么区别？
* tensor parallel 为什么通常需要高速 GPU 通信？
* pipeline parallel 为什么会有 bubble？
* 3D parallel 是什么？
* FSDP 和 tensor parallel 可以一起用吗？
* 什么时候用 DP，什么时候用 TP，什么时候用 PP？

---

## 11. 阶段 5：vLLM 推理框架核心 Day 32–38
### 11.1 阶段目标
掌握 LLM 推理系统的核心概念，并能部署和 benchmark vLLM。

### 11.2 学习重点

| 模块                  | 需要掌握                                   |
| ------------------- | -------------------------------------- |
| prefill             | prompt 阶段，一次性处理输入 token                |
| decode              | 自回归生成阶段，每次生成一个 token                   |
| KV cache            | 存储历史 key/value，减少重复计算                  |
| PagedAttention      | 分页式管理 KV cache，降低碎片                    |
| continuous batching | 动态 batch，提高吞吐                          |
| tensor parallel     | 多 GPU 切分模型权重                           |
| prefix caching      | 重复 prefix 的 KV cache 复用                |
| metrics             | TTFT、ITL、TPOT、tokens/s、QPS、p95 latency |

### 11.3 实验任务
建立：

```text
inference/vllm_bench/
```

实验变量：

```text
model_name
tensor_parallel_size = 1 / 2
input_len = 128 / 512 / 2048 / 4096
output_len = 128 / 512
concurrency = 1 / 4 / 8 / 16 / 32
gpu_memory_utilization = 0.7 / 0.8 / 0.9
dtype = fp16 / bf16
quantization = 视模型支持情况选择
```

记录指标：

```text
TTFT
ITL
TPOT
output tokens/s
request/s
p50 latency
p95 latency
peak GPU memory
OOM 情况
```

### 11.4 阶段验收
必须产出：

```text
inference/vllm_bench/run_server.sh
inference/vllm_bench/run_benchmark.py
benchmarks/vllm_tp1_vs_tp2.csv
benchmarks/vllm_concurrency_sweep.csv
benchmarks/vllm_context_length_sweep.csv
reports/day38_vllm_inference_report.md
docs/kv_cache_memory_estimator.md
```

验收标准：
* [x] 能启动 vLLM OpenAI-compatible server。
* [x] 能用 benchmark 脚本压测推理服务。
* [x] 能记录 TTFT、ITL、tokens/s、p95 latency。
* [x] 能解释 prefill 和 decode 的区别。
* [x] 能估算 KV cache 显存。
* [x] 能比较 tensor_parallel_size=1 和 2 的差异。
* [x] 能解释为什么并发提高后吞吐和延迟会同时变化。

### 11.5 必须掌握的面试问题
* LLM 推理为什么分为 prefill 和 decode？
* KV cache 是什么？
* KV cache 显存如何估算？
* PagedAttention 解决了什么问题？
* continuous batching 为什么能提高吞吐？
* TTFT 和 ITL 分别代表什么？
* 为什么 batch 越大不一定越好？
* tensor parallel 推理为什么会有通信开销？

---

## 12. 阶段 6：推理优化与多框架对比 Day 39–45
### 12.1 阶段目标
从 " 会跑 vLLM" 升级到 " 能做推理系统性能实验 "。

### 12.2 学习重点

| 技术                   | 需要掌握                                                |
| -------------------- | --------------------------------------------------- |
| SGLang               | RadixAttention、prefix caching、structured generation |
| TensorRT-LLM         | NVIDIA LLM 推理优化栈                                    |
| quantization         | FP8、INT8、INT4、AWQ、GPTQ                              |
| speculative decoding | 小模型草稿加速大模型生成                                        |
| chunked prefill      | 长 prompt 场景下的调度优化                                   |
| prefix caching       | 复用相同前缀请求的 KV cache                                  |
| serving tradeoff     | throughput vs latency                               |

### 12.3 实验任务
主线：

```text
vLLM 深入 benchmark
```

支线：

```text
跑通 SGLang
做 vLLM vs SGLang 对比
```

选做：

```text
跑通 TensorRT-LLM 一个模型
做 TensorRT-LLM 简单 benchmark
```

对比维度：

```text
同一模型
同一 GPU
同一 input length
同一 output length
同一 concurrency
比较 tokens/s、TTFT、ITL、p95 latency、显存
```

### 12.4 阶段验收
必须产出：

```text
benchmarks/vllm_vs_sglang.csv
benchmarks/quantization_comparison.csv
reports/day45_inference_optimization_report.md
docs/inference_metrics_cheatsheet.md
```

验收标准：
* [x] 能跑通至少一个 vLLM 优化实验。
* [x] 能跑通 SGLang 或 TensorRT-LLM 中至少一个。
* [x] 能比较不同推理框架的吞吐和延迟。
* [x] 能解释量化对显存、速度和精度的影响。
* [x] 能解释 prefix caching 的适用场景。
* [x] 能写出推理优化报告。

### 12.5 必须掌握的面试问题
* vLLM 和 SGLang 的核心差异是什么？
* 什么是 prefix caching？
* 什么是 speculative decoding？
* 量化为什么可以降低显存？
* INT4 / INT8 / FP8 的区别是什么？
* 为什么推理优化要同时看吞吐和延迟？
* 什么场景更关注 TTFT？
* 什么场景更关注 tokens/s？

---

## 13. 阶段 7：Triton Kernel 与 Profiling Day 46–52
### 13.1 阶段目标
具备基础 GPU kernel 和性能分析能力。
这个阶段不要求成为 CUDA 专家，但要能够：

```text
写一个 kernel
跑 benchmark
用 profiler 看瓶颈
解释为什么快或慢
```

### 13.2 学习重点

| 模块                   | 需要掌握                  |
| -------------------- | --------------------- |
| Triton program model | program id、block、mask |
| memory access        | load、store、coalescing |
| kernel benchmark     | warmup、repeat、统计平均时间  |
| RMSNorm / LayerNorm  | LLM 常见 kernel         |
| fused kernel         | 减少访存和 kernel launch   |
| torch.profiler       | PyTorch 级别性能分析        |
| Nsight Systems       | 系统级 timeline          |
| Nsight Compute       | kernel 级指标            |

### 13.3 实验任务
必做：

```text
kernels/rmsnorm_triton.py
kernels/benchmark_rmsnorm.py
```

比较：

```text
PyTorch RMSNorm baseline
Triton RMSNorm kernel
不同 hidden size
不同 batch size
不同 dtype
```

选做：

```text
LayerNorm Triton kernel
SwiGLU fused kernel
RoPE kernel
dequant kernel
```

记录指标：

```text
latency
GB/s
speedup
kernel launch overhead
memory bandwidth utilization
```

### 13.4 阶段验收
必须产出：

```text
kernels/rmsnorm_triton.py
kernels/benchmark_rmsnorm.py
benchmarks/triton_rmsnorm_vs_torch.csv
reports/day52_triton_kernel_report.md
docs/gpu_kernel_basic_notes.md
```

验收标准：
* [x] 能写出一个可运行 Triton kernel。
* [x] 能和 PyTorch baseline 对比。
* [x] 能说明该 kernel 是 memory-bound 还是 compute-bound。
* [x] 能用 profiler 截取 trace。
* [x] 能解释 fused kernel 为什么可能更快。
* [x] 能写出 kernel benchmark 报告。

### 13.5 必须掌握的面试问题
* Triton 和 CUDA 的区别是什么？
* 什么是 memory-bound？
* 什么是 compute-bound？
* 为什么 LayerNorm / RMSNorm 通常是 memory-bound？
* fused kernel 为什么可能更快？
* block size、num_warps 会影响什么？
* 如何设计一个公平的 kernel benchmark？
* 如何用 profiler 判断瓶颈？

---

## 14. 阶段 8：项目整合、简历与投递 Day 53–60
### 14.1 阶段目标
把前面所有实验整理成可展示的求职材料。
此阶段不要再疯狂学新框架，重点是：

```text
项目可复现
README 清楚
benchmark 完整
报告漂亮
简历 bullet 有数据
面试能讲
```

### 14.2 整理任务
整理三个核心项目：
1. Mini LLM Training Infra Lab
2. LLM Inference Benchmark Lab
3. Triton Kernel Lab
每个项目必须有：

```text
README.md
Quick Start
实验命令
benchmark 结果
关键图表
结论分析
已知限制
后续计划
```

### 14.3 简历准备
准备以下材料：

```text
中英文简历各一版
GitHub 项目链接
项目 README
3 个项目 bullet
1 分钟自我介绍
3 分钟项目介绍
10 分钟深度项目讲解
常见面试问题文档
```

### 14.4 投递策略
优先投递：

```text
AI Infrastructure Intern
ML Systems Intern
LLM Inference Intern
Distributed Training Intern
GPU Performance Intern
Deep Learning Systems Intern
PyTorch Infrastructure Intern
```

同时搜索关键词：

```text
vLLM
LLM Serving
Distributed Training
FSDP
NCCL
Triton
CUDA
Inference Optimization
Model Serving
ML Infrastructure
```

### 14.5 阶段验收
必须产出：

```text
README.md
reports/final_60d_summary.md
docs/resume_bullets.md
docs/interview_questions.md
docs/project_pitch.md
```

验收标准：
* [x] 三个项目都能从 README 跑起来。
* [x] 每个项目都有 benchmark 数据。
* [x] 每个项目都有清晰的工程结论。
* [x] 已准备至少 3 组可写入简历的 AI Infra 项目经历（整份简历待本人排版）。
* [x] 已形成 DDP、FSDP、NCCL、vLLM、KV cache、Triton 的讲解材料（实际口述待模拟面试验证）。
* [ ] 至少完成 20 个岗位投递。
* [ ] 至少完成 3 次模拟面试复盘。

---

## 14A. 扩展阶段 9：Kubernetes AI 资源编排 Day 61–70

### 阶段目标

从单机训练/推理扩展到集群资源管理，能够设计并解释：

```text
priority queue -> filter -> score -> reserve/bind
CPU / memory requests and limits
exclusive GPU / MIG / time-slicing
PVC / StorageClass / CSI
CNI / NetworkPolicy / high-speed network tiers
private registry / image locality / pre-pull
quota / priority / topology / disruption policy
```

### 必须产出

```text
orchestration/resource_scheduler.py
orchestration/scenarios/*.json
orchestration/k8s/**/*.yaml
orchestration/validate_manifests.py
benchmarks/k8s_scheduler_decisions.json
benchmarks/k8s_scheduler_strategies.csv
benchmarks/k8s_manifest_validation.json
docs/kubernetes_resource_orchestration_tutorial.md
docs/kubernetes_cluster_validation_tutorial.md
reports/stage9_kubernetes_orchestration_report.md
```

### 验收标准

* [x] 本地模拟器支持 CPU、内存、GPU 单位、临时存储、网络和镜像局部性。
* [x] 实现 priority、Filter、Score、Reserve 和可解释拒绝原因。
* [x] 完成 binpack / balanced / spread 策略对照。
* [x] manifests 覆盖 quota、priority、GPU、RWX PVC、NetworkPolicy、镜像预热和 topology spread。
* [x] 静态策略门禁解析 16 个对象且 errors=0、warnings=0。
* [x] 写明 GPU sharing、CSI/CNI 和自定义 scheduler 的真实边界。
* [x] 完成 kubectl、kind/minikube、server-side dry-run、PVC/CNI/GPU 和故障演练教程。
* [ ] 在真实 Kubernetes 集群完成 server-side dry-run、PVC bind、CNI policy、GPU allocation 和故障演练（当前无目标集群）。

---

## 14B. 扩展阶段 10：高级并行与推理调度 Day 71–75

### 14B.1 阶段目标

补齐从“会跑 TP/vLLM”到“能解释并配置多维服务并行、量化、异步调度和投机解码”的知识与可执行校验面。

### 14B.2 产出

```text
docs/advanced_parallel_quantization_serving.md
docs/vllm_async_scheduling.md
docs/speculative_decoding.md
scripts/speculative_decoding_math.py
tests/test_speculative_decoding_math.py
inference/vllm_bench/run_server.sh
```

### 14B.3 验收

* [x] 能区分 TP、PP、EP 的切分对象、通信与适用场景。
* [x] 能说明 EP 不负责 attention head 切分，并给出 GQA/MQA 的 Q/KV-head 与 TP 整除/复制规则。
* [x] 能比较 GPTQ、AWQ、FP8 的校准方式、数据类型、kernel 与质量边界。
* [x] vLLM 启动脚本支持 TP/PP/DP/EP、量化、API key、async scheduling 和 speculative config。
* [x] 能区分客户端 asyncio、continuous batching、chunked prefill 与 engine async scheduling。
* [x] 给出投机解码精确 rejection sampling、residual distribution、接受率和理想化 speedup 公式。
* [x] 用自动化测试验证 rejection correction 恢复 target distribution。
* [x] 说明投机解码解决的瓶颈、论文级代表收益和端到端变慢条件。
* [ ] PP/EP、GPTQ/AWQ、async on/off 和 speculative decoding 真实 A/B（当前两卡、小模型和 checkpoint 条件不足；不得伪造）。

---

## 15. 最终项目清单
### 15.1 项目一：Mini LLM Training Infra Lab
项目定位：

```text
训练框架 / 分布式训练 / PyTorch / DDP / FSDP / NCCL
```

项目内容：

```text
单卡训练
AMP
gradient accumulation
checkpoint / resume
DDP
FSDP
activation checkpointing
torch.profiler
DDP vs FSDP benchmark
```

最终展示材料：

```text
training/README.md
training/mini_gpt_train.py
training/ddp_train.py
training/fsdp_train.py
benchmarks/ddp_vs_fsdp_memory.csv
reports/training_infra_report.md
```

---

### 15.2 项目二：LLM Inference Benchmark Lab
项目定位：

```text
LLM 推理框架 / vLLM / KV cache / continuous batching / tensor parallel
```

项目内容：

```text
vLLM OpenAI-compatible server
TP=1 vs TP=2
concurrency sweep
context length sweep
KV cache memory estimator
TTFT / ITL / p95 latency / tokens/s benchmark
vLLM vs SGLang 对比
```

最终展示材料：

```text
inference/README.md
inference/vllm_bench/run_server.sh
inference/vllm_bench/run_benchmark.py
benchmarks/vllm_concurrency_sweep.csv
benchmarks/vllm_tp1_vs_tp2.csv
reports/inference_benchmark_report.md
```

---

### 15.3 项目三：Triton Kernel Lab
项目定位：

```text
GPU kernel / Triton / profiling / performance optimization
```

项目内容：

```text
RMSNorm Triton kernel
PyTorch baseline
latency benchmark
GB/s 计算
torch.profiler trace
Nsight Systems trace
bottleneck analysis
```

最终展示材料：

```text
kernels/README.md
kernels/rmsnorm_triton.py
kernels/benchmark_rmsnorm.py
benchmarks/triton_rmsnorm_vs_torch.csv
reports/triton_kernel_report.md
```

---

### 15.4 差异化项目：AI Infra for RF / EDA Workloads
项目定位：

```text
AI Infra + Scientific Computing + RFIC / EDA
```

可包装内容：

```text
ADS 自动仿真
EM 数据生成
surrogate model 训练
本地 LLM / vLLM 服务
Agent 调用仿真工具
多任务调度
benchmark 与实验记录
```

这个项目是你的差异化优势。大多数 AI Infra 实习候选人只有通用 LLM demo，而你可以展示一个真实科研工程场景中的 AI Infra pipeline。

### 15.5 项目四：Kubernetes AI Resource Orchestration Lab

项目定位：

```text
Kubernetes / scheduler / GPU resource management / CSI / CNI / image lifecycle
```

项目内容：

```text
explainable filter-score-reserve simulator
CPU/GPU/storage/network/image mixed scheduling
binpack vs spread fragmentation experiment
ResourceQuota / PriorityClass / PVC / NetworkPolicy
NVIDIA time-slicing boundary
manifest policy validation and cluster runbook
```

最终展示材料：

```text
orchestration/resource_scheduler.py
orchestration/k8s/
benchmarks/k8s_scheduler_strategies.csv
docs/kubernetes_resource_orchestration_tutorial.md
reports/stage9_kubernetes_orchestration_report.md
```
---

## 16. 每阶段验收总表

| 阶段   |        时间 | 核心主题               | 必须产出                                   | 是否完成 |
| ---- | --------: | ------------------ | -------------------------------------- | ---- |
| 阶段 0 |   Day 1–3 | 环境与仓库              | env report、GPU inventory、NCCL baseline | [x]  |
| 阶段 1 |  Day 4–10 | 单卡训练               | mini GPT、AMP benchmark、显存报告            | [x]  |
| 阶段 2 | Day 11–17 | DDP / NCCL         | DDP 脚本、1GPU vs 2GPU benchmark          | [x]  |
| 阶段 3 | Day 18–24 | FSDP / ZeRO        | FSDP 脚本、DDP vs FSDP 显存对比               | [x]  |
| 阶段 4 | Day 25–31 | 并行训练               | TP 实验、DP/TP/PP 总结                      | [x]  |
| 阶段 5 | Day 32–38 | vLLM 推理            | vLLM benchmark、KV cache 估算器            | [x]  |
| 阶段 6 | Day 39–45 | 推理优化               | vLLM vs SGLang、量化对比                    | [x]  |
| 阶段 7 | Day 46–52 | Triton / Profiling | RMSNorm kernel、profiler 报告             | [x]  |
| 阶段 8 | Day 53–60 | 求职转化               | README、简历、项目 pitch、投递记录                | 部分：工程材料完成，外部行动待执行 |
| 扩展阶段 9 | Day 61–70 | Kubernetes 编排与调度 | 调度模拟器、manifests、策略实验、教程 | 本地完成；真实集群待验收 |
| 扩展阶段 10 | Day 71–75 | TP/PP/EP、量化、异步与投机解码 | 部署脚本、公式校验器、专题教程 | 知识与代码完成；多卡/量化/投机 A/B 待验收 |

---

## 17. 面试知识点清单
### 17.1 训练框架
* [ ] PyTorch autograd 是什么？
* [ ] backward 过程中保存了哪些中间变量？
* [ ] AMP 为什么能加速？
* [ ] fp16 和 bf16 有什么区别？
* [ ] gradient accumulation 的作用是什么？
* [ ] activation checkpointing 为什么省显存？
* [ ] Adam optimizer states 包含哪些内容？
* [ ] 训练显存如何估算？

### 17.2 分布式训练
* [ ] DDP 的原理是什么？
* [ ] DDP 为什么需要 all-reduce？
* [ ] all-reduce、all-gather、reduce-scatter 区别是什么？
* [ ] NCCL 的作用是什么？
* [ ] global batch size 如何计算？
* [ ] 为什么多卡训练不是线性加速？
* [ ] FSDP 和 DDP 区别是什么？
* [ ] ZeRO-1、ZeRO-2、ZeRO-3 区别是什么？
* [ ] Tensor Parallel 如何切 Linear 层？
* [ ] Pipeline Parallel 为什么有 bubble？

### 17.3 推理框架
* [ ] prefill 和 decode 的区别是什么？
* [ ] KV cache 是什么？
* [ ] KV cache 显存怎么估算？
* [ ] PagedAttention 解决了什么问题？
* [ ] continuous batching 为什么提高吞吐？
* [ ] TTFT、ITL、TPOT 分别是什么？
* [ ] 为什么推理 batch size 不是越大越好？
* [ ] tensor parallel 推理为什么会引入通信？
* [ ] prefix caching 适合什么场景？
* [ ] speculative decoding 的核心思想是什么？

### 17.4 GPU 性能
* [ ] 什么是 memory-bound？
* [ ] 什么是 compute-bound？
* [ ] FLOPS 和 memory bandwidth 分别限制什么？
* [ ] Triton 和 CUDA 的区别是什么？
* [ ] fused kernel 为什么可能更快？
* [ ] 如何设计一个公平的 benchmark？
* [ ] torch.profiler 能看到什么？
* [ ] Nsight Systems 和 Nsight Compute 区别是什么？

---

## 18. 简历项目表达模板
### 18.1 训练框架项目

```text
Implemented a reproducible LLM training benchmark on 2× NVIDIA GPUs, comparing DDP and FSDP in memory usage, tokens/s, communication overhead, and checkpoint/resume behavior.
```

中文版：

```text
实现了一套可复现的 LLM 训练 benchmark，在 2× NVIDIA GPU 上对比 DDP 与 FSDP 的显存占用、tokens/s、通信开销和 checkpoint/resume 行为。
```

---

### 18.2 推理框架项目

```text
Built an LLM inference benchmarking suite for vLLM, measuring TTFT, ITL, p95 latency, output tokens/s, KV cache memory usage, and tensor parallel scaling under different concurrency and sequence lengths.
```

中文版：

```text
构建了 vLLM 推理 benchmark 系统，在不同并发和上下文长度下评估 TTFT、ITL、p95 latency、tokens/s、KV cache 显存占用和 tensor parallel 扩展效果。
```

---

### 18.3 Triton Kernel 项目

```text
Implemented Triton RMSNorm/LayerNorm kernels and benchmarked them against PyTorch baselines using torch.profiler and Nsight Systems, analyzing memory bandwidth bottlenecks and kernel-level speedups.
```

中文版：

```text
实现 Triton RMSNorm / LayerNorm kernel，并使用 torch.profiler 和 Nsight Systems 与 PyTorch baseline 进行性能对比，分析 memory bandwidth 瓶颈和 kernel 级加速效果。
```

---

### 18.4 RF / EDA 差异化项目

```text
Developed an AI infrastructure pipeline for RF/EDA workloads, integrating automated EM simulation, dataset generation, surrogate model training, local LLM serving, and agent-based ADS workflow automation.
```

中文版：

```text
构建面向 RF/EDA 工作负载的 AI Infra pipeline，集成自动 EM 仿真、数据集生成、surrogate 模型训练、本地 LLM 推理服务和基于 Agent 的 ADS 工作流自动化。
```

---

## 19. 推荐仓库结构

```text
ai-infra-60d/
README.md
progress.md
training/
README.md
mini_gpt_train.py
ddp_train.py
fsdp_train.py
configs/
scripts/
inference/
README.md
vllm_bench/
run_server.sh
run_benchmark.py
analyze_results.py
sglang_bench/
configs/
kernels/
README.md
rmsnorm_triton.py
layernorm_triton.py
benchmark_rmsnorm.py
benchmark_layernorm.py
benchmarks/
gpu_inventory.md
nccl_baseline.csv
single_gpu_amp_vs_fp32.csv
ddp_1gpu_vs_2gpu.csv
ddp_vs_fsdp_memory.csv
vllm_concurrency_sweep.csv
vllm_tp1_vs_tp2.csv
triton_rmsnorm_vs_torch.csv
reports/
day03_env_report.md
day10_single_gpu_training_report.md
day17_ddp_nccl_report.md
day24_fsdp_zero_report.md
day31_parallelism_report.md
day38_vllm_inference_report.md
day45_inference_optimization_report.md
day52_triton_kernel_report.md
final_60d_summary.md
docs/
training_memory_breakdown.md
ddp_nccl_notes.md
fsdp_vs_zero.md
dp_tp_pp_cp_cheatsheet.md
kv_cache_memory_estimator.md
inference_metrics_cheatsheet.md
gpu_kernel_basic_notes.md
interview_questions.md
resume_bullets.md
project_pitch.md
scripts/
collect_env.sh
run_nccl_test.sh
plot_benchmark.py
```

---

## 20. 每日实验记录模板

````markdown
# Day XX 实验记录
## 1. 今日目标
- [ ]
- [ ]
- [ ]
## 2. 今日环境
| 项目 | 内容 |
|---|---|
| 机器 |  |
| GPU |  |
| CUDA |  |
| PyTorch |  |
| NCCL |  |
| vLLM |  |
| commit hash |  |
## 3. 今日实验
### 实验 1：
命令：
```bash
````

配置：

```text
```

结果：

| 指标          | 数值 |
| ----------- | -: |
| step time   |    |
| tokens/s    |    |
| peak memory |    |
| p95 latency |    |

结论：

```text
```

## 4. 遇到的问题

| 问题 | 原因 | 解决方式 |
| -- | -- | ---- |
|    |    |      |

## 5. 今日收获
## 6. 明日计划
* [ ]

* [ ]

* [ ]

````
---
## 21. 周报模板
```markdown
# Week X 周报
## 1. 本周主题
```text
````

## 2. 本周完成内容
* [ ]

* [ ]

* [ ]

## 3. 本周产出文件

```text
```

## 4. Benchmark 汇总

| 实验 | 配置 | 关键结果 | 结论 |
| -- | -- | ---- | -- |
|    |    |      |    |

## 5. 本周最重要的技术结论
## 6. 本周踩坑

| 问题 | 原因 | 解决方案 |
| -- | -- | ---- |
|    |    |      |

## 7. 可以写进简历的内容

```text
```

## 8. 下周计划
* [ ]

* [ ]

* [ ]

````
---
## 22. 9 月前最终验收标准
到 9 月前，必须达到以下标准：
### 22.1 项目验收
- [x] 有一个完整 GitHub 仓库（已配置 origin，本轮未推送）。
- [x] 有清晰 README。
- [x] 有训练框架项目。
- [x] 有推理框架项目。
- [x] 有 Triton / profiling 项目。
- [x] 每个项目都有 benchmark 数据。
- [x] 每个项目都有实验报告。
- [x] 每个项目都能从 README 复现。
### 22.2 技术验收
必须能独立解释：
- [ ] PyTorch autograd
- [ ] AMP / fp16 / bf16
- [ ] Adam optimizer states
- [ ] DDP
- [ ] NCCL all-reduce
- [ ] FSDP
- [ ] ZeRO
- [ ] Tensor Parallel
- [ ] Pipeline Parallel
- [ ] vLLM
- [ ] KV cache
- [ ] PagedAttention
- [ ] continuous batching
- [ ] TTFT / ITL / p95 latency
- [ ] Triton kernel
- [ ] memory-bound / compute-bound
- [ ] torch.profiler
- [ ] Nsight Systems
### 22.3 求职验收
- [ ] 中文简历完成。
- [ ] 英文简历完成。
- [x] GitHub README 完成。
- [x] 3 个项目 pitch 完成。
- [x] 30 个以上面试问题整理完成（现有 50 题）。
- [ ] 20 个岗位投递完成。
- [ ] 3 次模拟面试完成。
- [x] 已准备 1 分钟自我介绍脚本（口述待验证）。
- [x] 已准备 3 分钟项目介绍脚本（口述待验证）。
- [x] 已准备 10 分钟深入讲解提纲（口述待验证）。
---
## 最终总结
这 60 天最重要的不是“学了多少框架”，而是形成下面这套能力闭环：
```text
能跑实验
→ 能记录数据
→ 能分析瓶颈
→ 能优化系统
→ 能写报告
→ 能讲给面试官听
````

最终求职时，你应该把自己定位成：

```text
面向 LLM 训练与推理系统的 AI Infra 候选人，
具备 PyTorch 分布式训练、vLLM 推理 benchmark、
GPU profiling 和 Triton kernel 基础，
并且拥有真实 GPU 服务器实验经验。
```
