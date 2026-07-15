# AI Infra 项目讲解脚本

## 1 分钟自我介绍

我主要在补齐 AI Infra 的训练、推理和 GPU kernel 能力。这个仓库不是模型应用 demo，而是一条可复现实验链：我从 Mini GPT 的 AMP、checkpoint 和 profiler 开始，继续实现双卡 DDP、FSDP 分片和 toy Tensor Parallel；推理侧用同一个流式客户端测 vLLM/SGLang 的 TTFT、ITL、p95、吞吐与 KV cache；最后用 Triton 实现 RMSNorm 并做 27 组 correctness/performance 对照。我最重视的是受控变量和证据边界，比如 DDP 双卡实测 1.80× 而不是声称线性加速，FP8 只报告性能而不声称未测的精度无损。

## 3 分钟项目介绍

### 问题

目标是回答三个系统问题：训练如何扩展且节省显存、推理如何在吞吐和延迟之间取舍、一个融合 kernel 为什么会更快。

### 方法

训练项目保持相同 Mini GPT 和数据生成逻辑，比较单卡、DDP、FSDP 与 TP。DDP 的吞吐按最慢 rank step time 计算，FSDP 同时验证 sharded checkpoint/resume。推理项目固定模型、GPU、token 长度和并发，用 OpenAI streaming 事件计算 TTFT/ITL；缓存实验显式使用重复 prefix，框架对照显式使用不同 prompt 和 warm-up。Triton 项目先写 PyTorch reference，再做 FP32 accumulation、mask load/store 和 correctness gate，最后 benchmark。

### 结果

双卡 DDP 1.80×、效率 90%；FSDP 每卡峰值显存下降 36.4%，加 activation checkpointing 后相对 DDP 下降 63.4%。vLLM 并发 1→32 吞吐增长约 26.9×，但 TTFT 同时上升；小模型 TP2 比 TP1 慢约 9.7%，却将 KV capacity 翻倍。Triton RMSNorm 对显式 PyTorch baseline 的中位加速为 5.37×。

### 工程判断

结果没有单一“最佳配置”：DDP 偏吞吐，FSDP 偏容量；TP 对大模型是容量工具，对小模型可能是通信负担；prefix cache 依赖真实命中率；kernel speedup 必须说明 baseline。仓库保存代码、CSV、请求级 JSON、server log、trace 和失败复盘，便于复现和审计。

## 10 分钟深挖提纲

1. **实验定义（1 分钟）**：硬件/版本、固定变量、指标公式、warm-up 和失败处理。
2. **训练数据路径（2 分钟）**：forward/backward/optimizer；DDP all-reduce；FSDP reduce-scatter/all-gather；global batch 公式。
3. **显存与 checkpoint（1.5 分钟）**：参数、梯度、optimizer、activation；FULL_SHARD；DCP state dict；activation recompute。
4. **推理调度（2 分钟）**：prefill/decode、KV cache、PagedAttention、continuous batching、TTFT/ITL。
5. **受控实验（1 分钟）**：为什么框架对照要唯一 prompt 和 warm-up；为什么缓存实验反而要公共 prefix。
6. **Triton kernel（1.5 分钟）**：program id、block/mask、reduction、融合减少中间流量、为什么 RMSNorm memory-bound。
7. **限制与下一步（1 分钟）**：0.5B 模型、单轮基准、未做质量评测/Nsight hardware counters；下一步重复实验和更大模型。

## 四个项目各 90 秒版本

### Training Infra Lab

我用同一个 Mini GPT 和合成 next-token 任务构建单卡、DDP、FSDP、TP 对照，避免模型和数据变化污染系统结论。双卡 DDP 实测 1.80×、90% scaling efficiency；25.6M 模型使用 FSDP 后每卡峰值从 790 MiB 降至 503 MiB，activation checkpointing 后为 289 MiB，但吞吐随之下降。工程上还实现了 sharded checkpoint/resume，并保留本机 NCCL P2P 超时与回退证据。这个项目说明我不只会调用 API，还能解释 collective、显存构成和容量/吞吐权衡。

### Inference Benchmark Lab

我实现了一个 OpenAI streaming 客户端，用 token-ID prompt 精确控制长度并测 TTFT、ITL、TPOT、吞吐、p95 和显存。vLLM 并发 1 到 32 时吞吐增长约 26.9 倍，但 TTFT 同时升高；0.5B 模型上 TP2 更慢，却把 KV capacity 约翻倍。我还完成 FP8、prefix caching 和 SGLang 对照。首轮相同 prompt 导致缓存偏差后，我把正式实验改成唯一 prompt、独立 warm-up，并保留异常日志，体现了受控 benchmark 的方法。

### Triton Kernel Lab

我先写可读的 PyTorch RMSNorm reference，再用 Triton 把平方归约、归一化和 affine 融合为单 kernel。实现使用 FP32 accumulation、mask 处理非 2 次幂 hidden，并对 27 组 dtype/shape 做 correctness gate。相对显式 PyTorch math baseline，中位加速 5.37 倍、最高 10.71 倍。我会明确说明收益主要来自减少 launch 和中间显存流量，也不会把它冒充对 vendor fused kernel 的优势。

### Kubernetes AI Resource Orchestration Lab

我把单机 AI Infra 扩展到 Kubernetes 资源编排，先实现 queue、Filter、Score、Reserve 的可解释模拟器，再把 CPU/内存 requests、GPU extended resources、RWX PVC、网络节点池、镜像预热、quota 和 priority 映射成 16 个 Kubernetes 对象。策略回放显示 binpack 能保留更大的连续空闲块，spread 能把最大节点 CPU 从 100% 降到 75%，但会牺牲镜像命中。我明确区分了静态策略校验与真实 CSI/CNI/GPU Operator 验收，避免把 YAML 写完等同于系统已运行。

## 面试官追问时的证据入口

- “加速怎么算”：`benchmarks/ddp_1gpu_vs_2gpu.csv`
- “FSDP 省多少”：`benchmarks/ddp_vs_fsdp_memory.csv`
- “TTFT/ITL 怎么算”：`inference/vllm_bench/run_benchmark.py`
- “TP2 为什么更慢”：`reports/day38_vllm_inference_report.md`
- “kernel 是否正确”：`tests/test_rmsnorm_triton.py`
- “失败是否隐藏”：`implementation.md` 与 `benchmarks/*logs/`
