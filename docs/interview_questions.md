# AI Infra 面试问题（50 题速答）

## 训练与显存

1. **Autograd 做什么？** 动态记录 tensor op 形成反向图，backward 按链式法则累积 leaf gradients。
2. **训练显存由什么组成？** 参数、梯度、optimizer state、activation、临时 workspace、allocator cache；必须说明 dtype 与是否分片。
3. **FP16 与 BF16？** FP16 尾数多但指数窄，常需 loss scaling；BF16 指数与 FP32 相同、范围更稳但精度更低。
4. **AMP 为什么可能不加速？** 小模型/小 batch 的 cast 和 launch 开销、硬件 kernel、memory-bound 都可能盖过 Tensor Core 收益。
5. **Gradient accumulation 有什么用？** 多个 microbatch 后更新一次，扩大 effective batch；DDP 可用 `no_sync()` 避免每次 all-reduce。
6. **Activation checkpointing 为什么省显存？** forward 不保存部分中间量，backward 重算，以计算换显存。
7. **Adam 状态是什么？** 一阶矩、二阶矩，常为每参数两个 FP32 tensor，另有参数/梯度和可能的 master weights。
8. **完整 checkpoint 应保存什么？** model、optimizer、scaler、step、配置、随机数状态；分布式还要处理每 rank shard 与一致性。

## 分布式训练

9. **DDP 的核心？** 各 rank 持完整模型和不同数据，backward bucket 就绪后 all-reduce 梯度，使参数更新一致。
10. **为什么不是线性加速？** 通信、同步等待、input pipeline、固定开销与 workload 不均衡。
11. **Global batch 怎么算？** per-rank batch × world size × gradient accumulation steps。
12. **All-reduce / all-gather / reduce-scatter？** 前者聚合并把结果给所有 rank；all-gather 拼接 shard；reduce-scatter 先归约再把结果分片。
13. **NCCL 是什么？** 为 GPU collective 提供拓扑感知通信 kernel/transport 的库；PyTorch process group 调用它。
14. **Profiler 中谁是瓶颈？** 看 GPU timeline、kernel duration、通信与计算是否 overlap，并以关键路径而非事件数量判断。
15. **DDP 和 FSDP？** DDP 复制参数/梯度/optimizer，偏吞吐；FSDP 分片这些状态并按需 all-gather，偏容量但通信更多。
16. **ZeRO 三阶段？** Stage 1 分 optimizer，Stage 2 再分 gradient，Stage 3 再分 parameter；FSDP FULL_SHARD 接近 Stage 3。
17. **TP 如何切 Linear？** column parallel 切输出维，后续常需 gather；row parallel 切输入维，局部 matmul 后 all-reduce。
18. **PP bubble 是什么？** pipeline 填充/排空时部分 stage 空闲；更多 microbatch 可摊薄但增加调度和 activation 管理成本。

## LLM 推理

19. **Prefill 与 decode？** prefill 对 prompt 做并行计算，算力密集；decode 每步一个 token，频繁读权重/KV，常受带宽与调度限制。
20. **KV cache？** 保存每层历史 K/V，避免每个 decode step 重算历史 token attention projections。
21. **KV cache 怎么估？** 约 `2 × layers × kv_heads × head_dim × tokens × bytes_per_element`，再乘 batch/并发并考虑 TP 分片和 allocator overhead。
22. **PagedAttention 解决什么？** 用逻辑到物理 block 映射管理非连续 KV，减少预留和碎片并支持动态序列。
23. **Continuous batching？** 请求完成后立即插入新请求，不等待静态 batch 全部完成，提高 GPU 占用。
24. **TTFT / ITL / TPOT？** TTFT 到首 token；ITL 相邻 token；TPOT 通常是首 token 后的平均生成时间。聚合口径必须公开。
25. **为什么吞吐与延迟会同时上升？** 更高并发改善 batch/GPU 利用率，但也增加排队和每轮调度工作。
26. **TP 推理什么时候有用？** 单卡放不下或模型计算足够大时；小模型可能被 collective 固定成本拖慢。
27. **Prefix caching 适合什么？** 大量共享 system prompt/RAG 模板/会话前缀；随机独立 prompt 收益有限。
28. **Speculative decoding？** 草稿模型提出多个 token，目标模型并行验证；收益取决于接受率与验证成本。
29. **FP8/INT8/INT4 怎么选？** 位宽越低容量潜力越大，但范围、校准、kernel 与质量风险不同；需硬件/workload/质量集共同评估。
30. **公平框架对比？** 固定模型 revision、硬件、长度、并发、采样、缓存与 warm-up，同一个客户端，同时报失败与长尾。

## GPU 与 Triton

31. **Memory-bound / compute-bound？** 性能分别受内存带宽或运算吞吐限制；用 arithmetic intensity 和 roofline 思考，再用硬件 counter 验证。
32. **RMSNorm 为什么常 memory-bound？** 每元素 FLOPs 少，却必须读 input/weight、做 reduction、写 output。
33. **Fusion 为什么快？** 减少 kernel launch、中间 tensor 物化和全局内存往返；寄存器压力过大时也可能变慢。
34. **Triton 与 CUDA？** Triton 以 block/program 抽象生成 GPU kernel，开发快；CUDA 控制更细、生态更完整，性能上都需实测。
35. **Block size/num warps 影响什么？** 并行度、访存合并、reduction、寄存器/共享内存占用和 occupancy。
36. **如何公平测 kernel？** 先 correctness，固定 shape/dtype/device，warm-up/JIT 后多次统计，避免异步计时错误，并说明 baseline 是否 fused。

## Kubernetes 资源编排

37. **Kubernetes 根据 request 还是实际使用量调度？** 根据 requests 与 node allocatable 做容量判断；实际使用量用于监控/弹性建议，不会自动替代已承诺容量。
38. **GPU 为什么不能直接请求 0.5？** device plugin extended resource 是整数且不可超卖；共享要由 MIG、time-slicing 或其他设备插件暴露离散资源。
39. **Filter 与 Score 的区别？** Filter 处理不可违反的容量/标签/卷约束；Score 在可行节点间优化碎片、拓扑、镜像和成本。
40. **Binpack 与 spread 怎么选？** Binpack 提高密度并保留大块空闲容量；spread 降低热点和故障相关性，但增加占用节点与冷启动。
41. **PVC 写 RWX 就一定能跨节点共享吗？** 不一定；StorageClass 对应的 CSI/backend 必须真正支持 RWX，PVC Bound 和跨节点 I/O 都要实测。
42. **NetworkPolicy 为什么可能无效？** API 对象由 CNI 执行；若 CNI 不支持或规则漏掉 DNS/依赖服务，会出现无隔离或业务中断。
43. **ImageLocality 能当硬约束吗？** 通常不能。镜像缓存是冷启动软偏好，资源和拓扑不可行时必须选择其他节点并拉取镜像。
44. **如何安全上线自定义 scheduler？** 先离线回放和 shadow score，再用独立 schedulerName/canary namespace，监控 Pending/SLO/抢占并保留 default-scheduler 回滚路径。

## 高级并行与推理调度

45. **EP 会拆 attention heads 吗？** 不会。EP 拆 MoE experts/routed tokens；attention heads 由 TP 切。vLLM 开 EP 后 expert group 通常为 `DP×TP`，attention 仍按 TP 或 DP replica 执行。
46. **GQA/MQA 多卡怎么拆头？** Query heads 通常必须整除 TP；KV heads 多于等于 TP 时也均匀切分，少于 TP 时可在多个 ranks 复制同一 KV head，并要求 TP 与 KV-head 数兼容。
47. **GPTQ、AWQ、FP8 核心差异？** GPTQ 用近似二阶信息做逐步误差补偿，AWQ 用 activation 统计保护显著通道，常见二者为 INT4 weight-only；FP8 是带指数的 8-bit 浮点，可做 W8A8/在线量化，是否更快取决于硬件 kernel。
48. **vLLM async scheduling 异步在哪里？** host 在上一批 GPU future 未完全回收时准备/提交后续 batch，用 batch queue 隐藏 CPU scheduling/sampling/IPC gap；它不消除单请求自回归依赖。
49. **投机解码如何保持 target 分布？** 候选 `x~q` 以 `min(1,p(x)/q(x))` 接受；拒绝时从 `norm(max(p-q,0))` 重采样，使 accepted mass 与 residual mass 之和恰好为 `p`。
50. **投机解码一定加速吗？** 不一定。理想收益由接受率、draft/target 延迟比、draft 长度和 block verification 成本决定；高并发已饱和、接受率低或 draft 太慢时可能无收益甚至变慢。

## 复习方法

每题用“定义 → 数据路径/collective → trade-off → 本仓库证据”回答 60–90 秒。不会的部分明确说验证方法，不用绝对化措辞掩盖边界。
