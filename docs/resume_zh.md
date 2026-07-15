# 中文简历草稿（AI Infra 方向）

> 将尖括号字段替换为真实信息后导出为一页 PDF。项目数字均来自本仓库；教育/联系方式不能代填。

## <姓名>

<手机号> · <邮箱> · GitHub: <仓库 URL> · <城市>

### 教育背景

**<学校>** — <专业>，<学位>　<开始年月>–<结束年月>

- 相关课程：操作系统、计算机网络、并行计算、深度学习、计算机体系结构（只保留真实课程）

### 技术能力

- Python、PyTorch、Linux、Git；DDP、FSDP、NCCL、Distributed Checkpoint
- vLLM、SGLang、KV cache、continuous batching、serving benchmark
- Triton、torch.profiler；Kubernetes scheduler、GPU extended resources、PVC/NetworkPolicy；CUDA/Nsight 基础

### 项目经历

**Mini LLM Training Infra Lab**　<仓库链接>

- 实现支持 FP32/FP16/BF16、梯度累积、完整 checkpoint/resume 与 profiler 的 Mini GPT 训练栈，并完成收敛、吞吐和显存的可复现实验。
- 实现 NCCL DDP 与 FSDP FULL_SHARD：双卡 DDP 达 1.80× 加速、90.0% scaling efficiency；将 25.6M 参数模型每卡峰值显存从 790.0 MiB 降至 502.8 MiB，叠加 activation checkpointing 后降至 289.1 MiB。
- 使用 PyTorch Distributed Checkpoint 保存/恢复 model 与 optimizer shards，并定位本机 NCCL P2P/CUMEM 超时，形成可复现回退与诊断记录。

**LLM Inference Benchmark Lab**　<仓库链接>

- 构建 OpenAI-compatible 流式压测工具，记录 TTFT、ITL、TPOT、QPS、p95 与 GPU memory，覆盖 vLLM 的 TP、并发和 128–4096 token context sweep。
- 在 Qwen2.5-0.5B 上测得并发 1→32 时输出吞吐从 647 提升至 17,423 tok/s，同时量化 TTFT 从 4.85 增至 18.72 ms 的吞吐/延迟权衡。
- 完成 BF16/FP8、prefix cache on/off 与 SGLang 受控对照；当前 workload 中 FP8 吞吐约 +9.1%，重复 4096-token prefix 时 cache 将 mean TTFT 降约 58.0%。

**Triton RMSNorm Kernel Lab**　<仓库链接>

- 实现 FP32 reduction 的融合 Triton RMSNorm，支持 FP16/BF16/FP32 与非 2 次幂 hidden size，27 组配置通过数值验证。
- 相对显式 PyTorch math baseline 实测中位 5.37×、最高 10.71× 加速，并保存 latency、effective bandwidth 与 Chrome trace，分析 memory-bound 和 launch overhead。

**Kubernetes AI Resource Orchestration Lab**　<仓库链接>

- 实现覆盖 CPU/GPU、共享存储、网络、镜像和优先级的可解释调度模拟器，并完成 binpack/balanced/spread 策略回放。
- 编写和静态验证 16 个 Kubernetes 对象，覆盖 quota、GPU extended resources、RWX PVC、NetworkPolicy、镜像预热和 scheduler profile；保留真实 CSI/CNI/GPU 集群验收边界。

### 其他经历（可选）

- <只填写真实竞赛、科研、开源贡献或实习；没有则删除本节>

### 使用前检查

- [ ] 所有尖括号字段已替换；没有虚构课程/经历。
- [ ] 控制在一页，数字与仓库 CSV 一致。
- [ ] 仓库公开后链接可访问，README Quick Start 可运行。
- [ ] 针对 JD 只保留最相关的 4–6 条 bullet。
