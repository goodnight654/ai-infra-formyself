# AI Infra 60 天工程总结

## 完成状态

本仓库已完成本机可执行的阶段 0–7 工程主线、扩展阶段 9 的 Kubernetes 本地实验，并补齐阶段 8 的求职材料和扩展阶段 10 的高级并行/推理调度知识与公式校验。外部个人行动——4090 换机验证、简历个人字段填写与最终导出、20 个岗位真实投递、3 次真人模拟面试——没有发生，因此保持待办。

## 四条项目主线

| 项目 | 实现 | 代表证据 | 核心判断 |
|---|---|---|---|
| Training Infra | Mini GPT、AMP、DDP/NCCL、FSDP/DCP、TP | 双卡 DDP 1.80×；FSDP peak 790.0→502.8 MiB | 并行策略首先是容量/通信/吞吐权衡 |
| Inference Lab | vLLM/SGLang、streaming metrics、TP/context/concurrency、FP8/cache | 并发 1→32：647→17,423 tok/s；prefix cache TTFT -58.0% | 必须固定 workload，并同时看吞吐和长尾 |
| Triton Kernel | fused RMSNorm、correctness、benchmark、trace | 27 configs，中位 5.37× vs 显式 PyTorch | fusion 主要减少 launch 与中间显存流量 |
| Kubernetes Orchestration | 多资源 scheduler、16 个 manifests、策略门禁 | 复杂场景 3/4 scheduled；binpack vs spread | 硬约束与软偏好分离，真实 CSI/CNI/GPU 待集群验收 |
| Advanced Serving | TP/PP/EP、head 切分、量化、async scheduling、speculative math | residual correction 自动测试恢复 target distribution | 配置/公式完成不等于端到端性能验收 |

## 能力闭环

```text
定义受控实验 -> 实现代码 -> 自动化 correctness gate -> GPU 实测
-> 保存 CSV/JSON/log/trace -> 解释 trade-off -> 形成简历与面试材料
```

代码设计遵循相同模式：训练/服务核心逻辑保持可直接运行；benchmark orchestration 独立在 `scripts/`；机器可读结果进入 `benchmarks/`；结论和局限进入 `reports/`；学习原理和复现方法进入 `docs/`。这使“教程”不会脱离真正执行过的代码。

## 关键实测结果

- 单卡 small Mini GPT：FP32 261,257 tok/s；BF16 247,244 tok/s，AMP peak allocated 低约 16.8%。小模型上 AMP 不必然更快。
- DDP：1 GPU 200,341 tok/s，2 GPU 360,688 tok/s，1.80×/90.0%。
- FSDP：25.6M 模型每 rank 502.82 MiB；activation checkpointing 后 289.08 MiB，但吞吐进一步下降。
- Toy TP：TP2 参数/显存分摊成功且数值等价，但吞吐仅 TP1 的约 60%。
- vLLM：并发提升扩大吞吐并增加 TTFT；TP2 在 0.5B 模型慢约 9.7%，但 KV capacity 约翻倍。
- 优化：动态 FP8 当前吞吐 +9.1%；重复 4096-token prefix 时 cache 将 mean TTFT 降约 58.0%。FP8 质量未评测。
- Triton RMSNorm：最大 FP32 误差 1.91e-6；相对显式 PyTorch math baseline 的中位 speedup 5.37×。

## 重要失败与修复

- NCCL 默认 P2P/CUMEM 在首次 all-reduce 超时；保留诊断并用 `NCCL_P2P_DISABLE=1` 回退。
- FSDP resume、CUDA RNG state、vLLM CLI 变更、SOCKS proxy、FlashInfer JIT、SGLang `LD_LIBRARY_PATH` 污染均有复现记录。
- 相同 prompt 的首轮框架对比触发缓存/调度偏差；正式实验改为唯一 prompt + warm-up，异常证据未删除。

## 当前证据边界

1. 主要模型规模小，适合学习系统机制，不代表大模型绝对性能。
2. 正式表格多为单轮工程基线；做公开性能结论前应增加重复轮次、置信区间和功耗。
3. 未做 FP8 质量集评测、TensorRT-LLM、speculative decoding 真实 A/B、PP/EP 与 GPTQ/AWQ 实测、Nsight Compute DRAM counters；投机解码当前只完成公式/配置/correctness。
4. 当前主机没有 RTX 4090；不能勾选该硬件验收。
5. 投递和真人面试必须由本人完成，模板不能替代真实记录。

## 下一步顺序

1. 按 `docs/project_pitch.md` 做第一次录屏自述，依据 `docs/interview_questions.md` 自测。
2. 在 `docs/resume_zh.md` / `docs/resume_en.md` 填入真实个人字段，按 JD 精简后导出一页 PDF。
3. 使用 `docs/application_tracker.csv` 完成 20 次真实投递。
4. 使用 `docs/mock_interview_template.md` 完成并复盘 3 次真人模拟面试。
5. 若继续工程扩展，优先准备兼容的 MoE、AWQ/GPTQ 和 target/draft checkpoints，完成 PP/EP、量化质量集与 speculative on/off 受控 A/B。
