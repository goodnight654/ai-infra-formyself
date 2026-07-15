# AI Infra 60d Progress

## 2026-07-06 阶段 0：环境与仓库规范

### 已完成

- 建立仓库目录：`training/`、`inference/`、`kernels/`、`benchmarks/`、`reports/`、`scripts/`、`docs/`。
- 采集系统、GPU、CUDA、PyTorch、NCCL、vLLM 版本。
- 生成 `benchmarks/gpu_inventory.md`。
- 生成 `reports/day03_env_report.md`。
- 生成 `benchmarks/nccl_baseline.csv`。
- 建立 `docs/experiment_log_template.md` 实验记录模板。
- 记录完整复现过程到 `implementation.md`。

### 当前真实结果

- 机器：`pisces4`
- OS：Rocky Linux 9.7
- GPU：2 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Driver：580.105.08
- Driver CUDA：13.0
- nvcc CUDA：13.0
- Python：3.13.13
- PyTorch：2.11.0+cu130
- NCCL：2.28.9
- vLLM：not installed

### 注意事项

- 默认 NCCL P2P/CUMEM 路径在第一次 `ALLREDUCE` 会超时。
- 当前可复现 NCCL baseline 使用 `NCCL_P2P_DISABLE=1`。
- 当前机器没有检测到 RTX 4090，因此阶段 0 里“4090 demo”没有在这台机器上验收。

## 2026-07-15 阶段 1：PyTorch 单卡训练

### 已完成

- 实现 pre-LN Mini GPT、causal SDPA attention 和可学习的合成 next-token 数据。
- 支持 fp32 / fp16 / bf16、gradient accumulation、AdamW 和 loss logging。
- 支持完整 checkpoint/resume：model、optimizer、GradScaler、step、配置和 RNG state。
- 支持 `torch.profiler`、Chrome trace、operator key averages 和峰值显存统计。
- 完成 small 模型精度与 batch sweep，产出两份真实 CSV。
- 完成单卡训练教程、代码设计思路、显存拆解和 Day 10 正式报告。
- 自动化测试共 7 项，包含 CPU forward 和 checkpoint/resume。

### 当前真实结果

- 模型：3,323,392 参数，4 layers / 4 heads / hidden 256，seq=128。
- fp32：261,257 tokens/s，peak allocated 131.18 MiB。
- fp16：238,385 tokens/s，peak allocated 109.18 MiB。
- bf16：247,244 tokens/s，peak allocated 109.18 MiB。
- bf16 batch 4 → 32：吞吐 117,829 → 882,258 tokens/s；显存 83.37 → 241.33 MiB。
- 三种精度均从约 6.30 loss 收敛到低于 0.4。

### 关键结论与踩坑

- AMP 降低了约 16.8% peak allocated，但当前小模型上 fp32 更快；不能脱离 workload 宣称 AMP 必然加速。
- checkpoint 经 `map_location=cuda` 加载时，CUDA RNG tensor 也会映射到 GPU；恢复前必须 `.cpu()`。
- 后续阶段 2 将复用同一模型与指标格式实现 DDP，比较 1 GPU / 2 GPU scaling。

## 2026-07-15 阶段 2：DDP / NCCL

### 已完成

- 实现 `torchrun` + NCCL + DDP 单机多进程训练。
- 每 rank 独立数据、bf16 AMP、gradient accumulation 与 `no_sync()`。
- 用最慢 rank step time 计算全局吞吐，采样 GPU utilization 和每 rank 峰值显存。
- 完成 1 GPU vs 2 GPU 与双卡 batch scaling 两份 CSV。
- 通过 profiler 提取底层 NCCL AllReduce kernel，去除通信别名重复计数。
- 完成 DDP/NCCL 教程、代码思路、排障顺序和 Day 17 报告。

### 当前真实结果

- per-rank batch=8：1 GPU 200,341 tokens/s；2 GPU 360,688 tokens/s。
- 双卡 speedup 1.80×，scaling efficiency 90.0%。
- 双卡 global batch 8 → 64：吞吐 202,383 → 1,468,243 tokens/s。
- profiler AllReduce kernel 占比：rank 0 为 44.4%，rank 1 为 73.0%。

### 约束

- 默认 NCCL P2P/CUMEM 仍会在当前主机超时；本阶段所有有效结果使用并记录 `NCCL_P2P_DISABLE=1`。
- 下一步进入 FSDP/ZeRO 显存分片阶段。

## 2026-07-15 阶段 3：FSDP / ZeRO / 显存优化

### 已完成

- 实现 block auto-wrap 的 FSDP FULL_SHARD、bf16 MixedPrecision 和梯度累积。
- 实现 non-reentrant activation checkpointing。
- 使用 PyTorch Distributed Checkpoint 保存/恢复 model 与 optimizer shards。
- 完成 medium 25.61M 参数的 DDP/FSDP 与 checkpointing 实测。
- 完成 ZeRO 阶段映射、教程、代码思路和 Day 24 报告。

### 当前真实结果

- DDP：790.03 MiB/rank、345,463 tokens/s。
- FSDP：502.82 MiB/rank、221,754 tokens/s；显存下降 36.4%。
- FSDP + activation checkpointing：289.08 MiB/rank、181,336 tokens/s。
- medium sharded checkpoint：294.61 MiB，成功从 step 5 恢复到 step 7。

### 约束与下一步

- DeepSpeed 未安装，因此没有伪造 ZeRO benchmark；教程使用准确的分片机制对照。
- PyTorch 2.11 提示 FSDP1 ShardedTensor 路径未来迁移到 DTensor。
- 下一步进入 Tensor/Pipeline Parallel 与 TorchTitan/Megatron 阶段。

## 2026-07-15 阶段 4：Tensor Parallel / 并行策略

### 已完成

- 选择计划路线 C，自行实现 column-parallel、row-parallel 与 autograd collectives。
- Attention Q/K/V 按 heads 切分，MLP expansion 维切分。
- TP=1/TP=2 使用同一逻辑权重和输入，自动验证数值等价。
- 完成 DP/TP/PP/SP/CP/3D Parallel 教程和 Transformer TP 切分图。
- 完成 210-step tiny 模型 benchmark 与 Day 31 报告。

### 当前真实结果

- TP=1/TP=2 initial loss、final loss 和 logits checksum 完全一致。
- 每 rank local parameters：141,056 → 91,456。
- Peak allocated：93.17 → 80.57 MiB。
- Tokens/s：2,186,181 → 1,312,338；TP=2 只有 TP=1 的约 60.0%。

### 结论

- tiny 模型 collective 固定成本超过计算收益，TP 不保证加速。
- 当前 `NCCL_P2P_DISABLE=1` SHM fallback 对高频 TP 通信尤其不利。
- 下一步建立独立 vLLM 推理环境并进入推理 benchmark。

## 2026-07-15 阶段 5：vLLM Serving

### 已完成

- 创建隔离 `.venv-vllm`，安装 vLLM 0.25.1+cu129，并在 RTX PRO 6000 上启动 OpenAI-compatible server。
- 实现流式 benchmark 客户端，记录 TTFT、ITL、TPOT、QPS、output tok/s、p50/p95 与 GPU memory。
- 完成 TP1/TP2、并发 1–32、context 128–4096 的真实实验。
- 完成 KV cache 公式/脚本、服务教程和 Day 38 报告。

### 当前真实结果

- 并发 1→32：647.3→17,422.9 output tok/s；mean TTFT 4.85→18.72 ms。
- TP1/TP2：2328.8/2103.8 tok/s；小模型 TP2 慢约 9.7%。
- TP1/TP2 KV capacity：6,464,752/13,034,720 tokens。

## 2026-07-15 阶段 6：推理优化与框架对照

### 已完成

- 运行 vLLM 动态 FP8 权重量化和 prefix cache on/off。
- 创建 `.venv-sglang`，安装 SGLang 0.5.15.post1 并跑通 OpenAI-compatible server。
- 对框架正式实验增加唯一 prompt 与 4 请求 warm-up，避免缓存和首次 JIT 污染。
- 完成指标速查、Day 45 报告，并保留相同 prompt 导致异常排队的首轮日志。

### 当前真实结果

- BF16→FP8：2290.7→2498.2 tok/s（+9.1%），ITL 1.658→1.509 ms；未做质量评测。
- 4096-token 重复 prefix：cache on/off mean TTFT 9.04/21.53 ms（on 低约 58.0%）。
- vLLM/SGLang：2321.7/2482.3 tok/s；mean TTFT 8.59/10.15 ms；mean ITL 1.662/1.537 ms。

## 2026-07-15 阶段 7：Triton RMSNorm

### 已完成

- 实现 FP32 accumulation 的 Triton RMSNorm，支持 fp16/bf16/fp32 和非 2 次幂 hidden。
- 27 组 shape/dtype 完成 correctness + `triton.testing.do_bench`。
- 保存 CSV、Chrome trace、GPU kernel 学习笔记和 Day 52 报告。

### 当前真实结果

- 相对显式 PyTorch math baseline：speedup 最低 2.06×、中位 5.37×、最高 10.71×。
- 最大 fp32 绝对误差 1.91e-6；观察到的最大低精度误差 1.56e-2。

## 2026-07-15 阶段 8：项目整合

### 已完成

- README 已覆盖训练、推理、Triton 三个核心项目的 Quick Start、结果、图表、限制与证据入口。
- 完成总报告、中英文简历 bullet、一页简历草稿、50 题面试速答、1/3/10 分钟项目讲解。
- 建立 20 行投递 tracker 和 3 次模拟面试复盘模板。

### 待本人执行

- 当前主机没有 RTX 4090，4090 CUDA demo 待换机。
- 中英文一页简历草稿已完成；姓名、教育、联系方式与仓库 URL 必须由本人填入后才能作为最终简历。
- 20 个岗位尚未真实投递，3 次真人模拟面试尚未发生；不得把空白模板当完成证据。

## 2026-07-15 扩展阶段 9：Kubernetes AI 资源编排

### 已完成

- 实现 queue → filter → score → reserve 的可解释调度模拟器。
- 资源模型覆盖 CPU、内存、GPU 整数单位、临时存储、网络能力、共享存储和镜像缓存。
- 完成复杂混合集群与 binpack/balanced/spread 策略实验。
- 编写 16 个 Kubernetes 对象，覆盖 quota、priority、GPU、RWX PVC、NetworkPolicy、image pre-pull、PDB 和 scheduler profile。
- 静态 manifest policy gate：16 resources，errors=0，warnings=0。
- 完成设计教程、真实集群 runbook 和 Stage 9 报告。
- 完成独立的 kubectl/kind/minikube 集群验证教程，覆盖 server-side dry-run、PVC Bind、CNI 正反断言、GPU 容量和故障演练。

### 当前真实结果

- 混合场景：urgent inference→gpu-01，distributed trainer→gpu-02，CPU preprocess→cpu-01；oversized GPU job 不可调度。
- binpack：1 个放置节点，最大 CPU 100%，largest free block 16000m，3 image hits。
- spread：2 个放置节点，最大 CPU 75%，largest free block 12000m，2 image hits。

### 待真实集群验证

- 当前环境只有 Podman，没有 kubectl/kind/minikube/helm 或目标 control plane。
- 尚未执行 server-side dry-run、PVC binding、NetworkPolicy enforcement、GPU/MIG/time-slicing allocation 和节点故障演练。

## 2026-07-15 扩展阶段 10：高级并行与推理调度

### 已完成

- 新增 TP/PP/EP 并行、GQA/MQA head 切分、GPTQ/AWQ/FP8 与服务化部署专题。
- 明确 EP 拆 experts、TP 拆 attention heads；给出 Q-head/KV-head 与 TP 的整除或 KV 复制条件。
- 扩展 vLLM 启动脚本，支持 PP/DP/EP、API key、async scheduling 和 speculative config。
- 从本机 vLLM 0.25.1 源码与现有 server log 核对 engine async scheduling 的 batch queue/placeholder 路径；区分客户端 asyncio、continuous batching 和引擎异步。
- 新增投机解码 rejection sampling、residual correction、期望产出与理想化 speedup 推导。
- 实现 `scripts/speculative_decoding_math.py`，并用测试验证 corrected output distribution 等于 target distribution。
- 记录 T5-XXL 2–3×、Chinchilla 70B 2–2.5× 的论文结果，同时明确它们不是本仓库实测。

### 证据边界

- 当前只完成高级并行/量化/投机的配置面、理论和公式 correctness；没有伪造 PP/EP、GPTQ/AWQ 或 speculative decoding 性能数据。
- 现有 vLLM benchmark 日志确认 async scheduling 自动启用，但没有 on/off A/B，不能把吞吐单独归因于异步调度。
- 后续真实验收需准备兼容的 MoE、AWQ/GPTQ、target/draft checkpoints，并按相同 workload 保存 acceptance、TTFT、ITL、吞吐、p95、显存和质量指标。
