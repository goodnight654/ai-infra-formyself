# AI Infra 项目简历 Bullet（中英文）

以下数字来自本仓库实测。投递前补上仓库 URL，不要把“单轮本机结果”写成普遍规律。

## 项目一：Mini LLM Training Infra Lab

中文：

- 基于 PyTorch 实现可复现 Mini GPT 训练栈，覆盖 FP32/FP16/BF16、梯度累积、完整 checkpoint/resume 与 profiler；在 RTX PRO 6000 上完成精度和 batch sweep，记录 tokens/s、显存与收敛数据。
- 实现 `torchrun` + NCCL DDP 与 FSDP FULL_SHARD，双卡 DDP 达 1.80× 加速、90.0% scaling efficiency；FSDP 将 25.6M 参数模型每卡峰值显存从 790.0 MiB 降至 502.8 MiB，叠加 activation checkpointing 后降至 289.1 MiB。
- 使用 PyTorch Distributed Checkpoint 保存/恢复 model 与 optimizer shards，并定位本机 NCCL P2P/CUMEM 首次 collective 超时，建立 `NCCL_P2P_DISABLE=1` 的可复现回退与审计日志。

English:

- Built a reproducible PyTorch Mini-GPT training stack with FP32/FP16/BF16, gradient accumulation, full checkpoint/resume, and profiler instrumentation; benchmarked convergence, throughput, and memory on RTX PRO 6000 GPUs.
- Implemented NCCL DDP and FSDP FULL_SHARD: achieved 1.80x two-GPU DDP speedup at 90.0% scaling efficiency, and reduced per-rank peak memory for a 25.6M-parameter model from 790.0 MiB to 502.8 MiB, or 289.1 MiB with activation checkpointing.
- Added sharded model/optimizer checkpointing with PyTorch Distributed Checkpoint and diagnosed a host-specific NCCL P2P/CUMEM timeout, documenting a reproducible fallback and evidence trail.

## 项目二：LLM Inference Benchmark Lab

中文：

- 构建 vLLM OpenAI-compatible 流式压测工具，精确记录 TTFT、ITL、TPOT、QPS、p95 与 GPU memory；完成 TP、并发和 128–4096 token context sweep。
- 在 Qwen2.5-0.5B 上验证 continuous batching：并发 1→32 时输出吞吐从 647 提升至 17,423 tok/s；同时量化 TTFT 从 4.85 增至 18.72 ms 的吞吐/延迟权衡。
- 完成 vLLM BF16/FP8、prefix cache on/off 与 SGLang 同机对照；FP8 在当前 workload 提升约 9.1% 吞吐，重复 4096-token prefix 时 caching 降低约 58.0% mean TTFT，并明确区分性能证据与未评测的模型质量。

English:

- Built an OpenAI-compatible streaming benchmark for vLLM that measures TTFT, ITL, TPOT, QPS, p95 latency, and GPU memory across tensor-parallel, concurrency, and 128–4096-token context sweeps.
- Quantified continuous batching on Qwen2.5-0.5B: output throughput scaled from 647 to 17,423 tok/s from concurrency 1 to 32, while TTFT increased from 4.85 to 18.72 ms.
- Benchmarked vLLM BF16/FP8, prefix-cache on/off, and SGLang under controlled inputs; observed a 9.1% FP8 throughput gain and 58.0% lower TTFT for repeated 4096-token prefixes, while explicitly separating systems performance from unmeasured model quality.

## 项目三：Triton Kernel Lab

中文：

- 用 Triton 实现融合 RMSNorm，采用 FP32 reduction 并支持 FP16/BF16/FP32 与非 2 次幂 hidden size；27 组配置全部通过数值校验。
- 对显式 PyTorch 数学 baseline 实测中位 5.37×、最高 10.71× 加速，并输出 latency、算法 effective GB/s 和 Chrome trace；解释 memory-bound、launch overhead 与中间张量流量，同时避免把结果外推到 vendor fused kernel。

English:

- Implemented a fused Triton RMSNorm with FP32 reduction, supporting FP16/BF16/FP32 and non-power-of-two hidden sizes; validated numerical correctness across 27 benchmark configurations.
- Achieved 5.37x median and 10.71x maximum speedup over an explicit PyTorch math baseline, with latency, effective-bandwidth, and Chrome-trace evidence; analyzed memory-bound behavior without extrapolating to vendor-fused kernels.

## 项目四：Kubernetes AI Resource Orchestration Lab

中文：

- 设计可解释的 AI workload 调度模拟器，覆盖 CPU/GPU、共享存储、网络、镜像局部性和优先级，实现 Filter/Score/Reserve 与 binpack/balanced/spread 策略回放。
- 编写并静态验证 16 个 Kubernetes 对象，覆盖 ResourceQuota、PriorityClass、GPU extended resources、RWX PVC、NetworkPolicy、镜像预热与 scheduler profile；明确区分本地策略证据和待集群验证的 CSI/CNI/GPU Operator 行为。

English:

- Built an explainable AI-workload scheduler simulator across CPU/GPU, shared storage, network capacity, image locality, and priority, with filter/score/reserve decisions and binpack/balanced/spread replay experiments.
- Authored and statically validated 16 Kubernetes objects spanning quotas, priorities, GPU extended resources, RWX storage, NetworkPolicy, image pre-pulling, and scheduler profiles, while separating local policy evidence from pending CSI/CNI/GPU-operator validation.

## 使用原则

1. 每份简历最多选择 3–5 条，与 JD 关键词匹配。
2. 面试时能指出模型规模、GPU、测量定义和限制。
3. 不写“精度无损”“线性加速”“生产级”之类未被证据支持的词。
