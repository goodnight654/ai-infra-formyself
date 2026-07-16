# KVForge 零基础完整教程

这个目录不是“命令速查表”，而是整个 KVForge 项目的教学主线。目标读者可以没有
LLM Infra、分布式训练、vLLM 或强化学习经验，但需要愿意运行命令、观察输出并记录
实验。

## 学习顺序

| 顺序 | 教程 | 学完后应能做到 |
| ---: | --- | --- |
| 0 | [00_project_overview.md](00_project_overview.md) | 理解项目解决的问题、M0-M5 和证据规则 |
| 1 | [01_environment_and_hardware.md](01_environment_and_hardware.md) | 建环境、识别两张 GPU、读拓扑并完成 NCCL 基线 |
| 2 | [02_model_registry_and_kv_math.md](02_model_registry_and_kv_math.md) | 读取模型结构并手算/验证 KV Cache |
| 3 | [03_vllm_serving_and_benchmark.md](03_vllm_serving_and_benchmark.md) | 启动 Single/TP/DP 服务并读懂 TTFT/ITL |
| 4 | [04_kv_control_plane.md](04_kv_control_plane.md) | 理解、运行并验证 Prefix Router、Policy Version 与 Cache Salt |
| 5 | [05_sft_and_fsdp2.md](05_sft_and_fsdp2.md) | 从数据与 Loss Mask 到 LoRA、FSDP2、Profiler 和断点恢复 |
| 6 | [06_grpo_from_first_principles.md](06_grpo_from_first_principles.md) | 从公式、Reward、Advantage 到可恢复 GRPO 闭环 |
| 7 | [07_weight_sync_and_policy_cache.md](07_weight_sync_and_policy_cache.md) | 验证 NCCL/IPC 权重同步、Sleep 与 KV 版本隔离 |
| 8 | [08_ablation_and_reporting.md](08_ablation_and_reporting.md) | 设计 E1–E8、读请求级指标、生成 Parquet/Grafana 和诚实报告 |
| 9 | [09_end_to_end_demo.md](09_end_to_end_demo.md) | 从空终端复现 GRPO、权重同步、Cache Version 和最终报告 |
| 10 | [10_auto_placement_and_kv_tuning.md](10_auto_placement_and_kv_tuning.md) | 自动选择 Single/DP/TP，并运行可审计的 KV 约束搜索 |
| 11 | [11_model_capability_probe.md](11_model_capability_probe.md) | 区分量化格式、运行时/硬件支持并真实加载模型 |
| 12 | [12_training_extensions.md](12_training_extensions.md) | 从零理解并实测 DDP、NF4 QLoRA 与 `torch.compile` 数值门槛 |
| 13 | [13_grpo_trl_reference.md](13_grpo_trl_reference.md) | 用真实 TRL 源码对照 GRPO loss、mask、KL 与梯度 |
| 14 | [14_vllm_cuda_graph_and_optimization_levels.md](14_vllm_cuda_graph_and_optimization_levels.md) | 公平比较 eager、CUDA Graph、O0/O2/O3 与编译缓存启动成本 |
| 15 | [15_speculative_decoding_from_zero.md](15_speculative_decoding_from_zero.md) | 从 draft/target 原理到接受率、低/高并发、质量门槛和失败实验审计 |
| 16 | [16_async_rollout_from_zero.md](16_async_rollout_from_zero.md) | 从 behavior policy、policy lag 到真实 rollout/trainer 流水线、双 GPU 验收和负部署门 |
| 17 | [17_lmcache_cpu_offload_from_zero.md](17_lmcache_cpu_offload_from_zero.md) | 从 KV 字节公式到 GPU 逐出、LMCache CPU 回取、带宽/RSS/延迟与失败实验审计 |
| 18 | [18_triton_grpo_loss_from_zero.md](18_triton_grpo_loss_from_zero.md) | 从概率比、clip 和 KL 推导到 Triton forward/backward、8-shape 微基准与真实 Qwen 参数对齐 |
| 19 | [19_lora_adapter_sync_from_zero.md](19_lora_adapter_sync_from_zero.md) | 从线性层和 PEFT A/B 到 vLLM 原生原地更新、完整 NCCL 对照、接收 hash、BF16 数值边界与失败审计 |
| 20 | [20_formal_w1_w3_w4_workloads_from_zero.md](20_formal_w1_w3_w4_workloads_from_zero.md) | 从 TTFT/ITL 基础到 W1 并发、W3 精确共享与 Prefix-Affinity、W4 原生多生成和 raw 追溯 |
| 21 | [21_fp8_kv_quality_gate_from_zero.md](21_fp8_kv_quality_gate_from_zero.md) | 从 BF16/FP8、scale 和 PPL 推导到固定生成、logprob、数学、16K 检索与失败候选门禁 |
| 22 | [22_system_observability_and_methodology_from_zero.md](22_system_observability_and_methodology_from_zero.md) | 从 Prometheus/NVML 到精确抢占重算插件、KV 淘汰、NCCL 边界和 clean-commit 方法学 |
| 23 | [23_dual_gpu_colocate_from_zero.md](23_dual_gpu_colocate_from_zero.md) | 从 TP/FSDP/Sleep 基础到双卡分阶段复用、NVML/step timeline、物理 shard hash、Level-2 失败与正式验收 |
| 24 | [24_model_scale_strategy_from_zero.md](24_model_scale_strategy_from_zero.md) | 从参数量、权重/KV 字节下界到 0.5B/1.5B Single/TP2 fresh load，以及 7B–70B 缺失 checkpoint 的诚实容量边界 |
| 25 | [25_policy_cache_fault_injection_from_zero.md](25_policy_cache_fault_injection_from_zero.md) | 从 KV Cache 与线性化入门，到 file lock/CAS、fsync/atomic replace、receiver hash 门禁、in-flight abort 和硬崩溃恢复 |
| 附录 | [troubleshooting.md](troubleshooting.md) | 持续维护所有真实故障、定位过程和回退方案 |

M0–M5 主线和 G01–G22 全文扩展均已完成。每章命令都对应本仓库当前接口；正式 GPU 结果、
控制面 fault injection 与失败边界保存在 `artifacts/` 和 `benchmarks/`，教程不会用示意数字
替代实测证据。

## 每章统一结构

每一章都必须包含：

1. 本章目标和前置知识；
2. 必要概念的直观解释；
3. 可复制的完整命令；
4. 命令每个关键参数的含义；
5. 预期输出以及如何判断成功；
6. 常见失败、定位顺序与安全回退；
7. 实验记录模板；
8. 小练习与验收问题；
9. 对应代码、测试和真实 artifact 的链接。

## 读者约定

- 所有命令默认从 `/home/wenlong/llmads/infra-formyself/kvforge` 执行。
- `$` 只表示终端提示符，不要把 `$` 一起复制。
- 看到 `REPLACE_ME` 必须替换成本机真实路径。
- `artifacts/` 保存一次运行的环境/状态证据；`benchmarks/raw/` 保存请求级原始数据；
  `benchmarks/processed/` 保存由原始数据计算出的表格。
- 先跑小 smoke test，再扩大模型、上下文和并发。这样更容易区分配置错误与资源不足。
