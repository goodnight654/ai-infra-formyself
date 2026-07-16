# RL_VLLM 全文实施与证据矩阵

最后更新：2026-07-17

本文件逐条跟踪根目录 `RL_VLLM.md`，用于区分：

- **主线已完成**：M0–M5 第一版验收和 E1–E8 主消融已有真实证据；
- **全文已完成**：设计章节、可选优化、Stretch、完整 workload 矩阵和观测要求也全部实现并实测。

当前结论：**主线与全文实施均已完成。** 下表 G01–G22 均已有代码、测试、原始 artifact、
报告和零基础教程证据；性能、硬件和环境阻塞边界仍按各报告原样保留。

## 已完成主线

| 范围 | 状态 | 权威证据 |
| --- | --- | --- |
| M0 硬件、拓扑、NCCL、环境锁 | 已完成 | `reports/m0_hardware_environment_report.md` |
| M1 Single/TP2/DP2 Serving | 已完成 | `reports/m1_unified_serving_report.md` |
| M2 KV Budget、三种 Router、Policy Cache | 已完成 | `reports/m2_kv_control_plane_report.md` |
| M3 Single/FSDP2 SFT、LoRA、Resume、Profiler | 已完成 | `reports/m3_training_framework_report.md` |
| M4 GRPO、NCCL/IPC、Sleep、Policy Transaction | 已完成 | `reports/m4_grpo_weight_sync_report.md` |
| M5 E1–E8 主矩阵、三份报告、Grafana | 已完成 | `reports/ablation_report.md` |

## 全文证据矩阵

状态只允许使用 `待实现`、`代码完成待实测`、`实测完成待报告`、`已完成`。

| ID | `RL_VLLM.md` 范围 | 当前状态 | 完成所需证据 |
| --- | --- | --- | --- |
| G01 | Hardware-Aware **自动** Placement | 已完成 | `artifacts/g01_auto_placement_matrix.json`、`reports/g01_g02_auto_placement_tuning_report.md` |
| G02 | `KVAutoTuner` | 已完成 | `artifacts/g02_kv_autotuner_summary.json`、`benchmarks/raw/g02_kv_autotuner_candidates.jsonl` |
| G03 | Model Registry 的 FP8/AWQ/GPTQ 与 vLLM 可加载性检查 | 已完成 | `artifacts/g03_model_capability_probe.json`、`reports/g03_model_registry_capability_report.md` |
| G04 | SFT DDP | 已完成 | `artifacts/g04_ddp_training.json`、`reports/g04_g06_training_extensions_report.md` |
| G05 | QLoRA | 已完成 | `artifacts/g05_qlora_training.json`、真实 168 个 `Linear4bit`、resume/hash 与显存证据 |
| G06 | SFT `torch.compile` | 已完成 | `artifacts/g06_torch_compile_training.json`；FP32 数值门槛通过，BF16 失败边界独立保留 |
| G07 | vLLM CUDA Graph 与 O0/O2/O3 | 已完成 | `artifacts/g07_vllm_optimization_matrix.json`、15 次隔离启动、255 个计量请求（另有 60 warmup）、`reports/g07_vllm_optimization_report.md` |
| G08 | Speculative Decoding / E11 | 已完成 | `artifacts/g08_speculative_decoding_matrix.json`、24 个单元/480 个计量请求、接受率、标准答案质量门槛与失败混杂审计、`reports/g08_speculative_decoding_report.md` |
| G09 | 双卡 FSDP2 Trainer + 双卡 vLLM 的 Colocate | 已完成 | `artifacts/g09_fsdp2_tp2_colocate.json`、三轮真实 TP2↔FSDP2 分阶段复用、双卡 NVML/step timeline/物理 shard hash、`reports/g09_dual_gpu_colocate_report.md` |
| G10 | 异步 Rollout / E9 | 已完成 | `artifacts/g10_sync_async_matrix.json`、24 个真实 optimizer step、lag/hash/双 GPU NVML、负质量部署门与 `reports/g10_async_rollout_report.md` |
| G11 | LMCache CPU Offload / E10 | 已完成 | `artifacts/g11_lmcache_cpu_offload_matrix.json`、6 次独立冷启动、GPU 逐出/CPU 回取、store/retrieve 带宽、RSS 与 `reports/g11_lmcache_cpu_offload_report.md` |
| G12 | Triton Fused GRPO Loss / E12 | 已完成 | `artifacts/g12_triton_grpo_loss_matrix.json`、8-shape/80 条 raw timing、loss/gradient/显存/速度门、真实 Qwen 单步 96 个 LoRA tensor 对齐与 `reports/g12_triton_grpo_loss_report.md` |
| G13 | LoRA Adapter Sync / E13 | 已完成 | `artifacts/g13_lora_sync_matrix.json`、6 次 fresh server、adapter/full payload、接收 hash、48 层 merge、同步时间与 `reports/g13_lora_adapter_sync_report.md` |
| G14 | W1 完整矩阵 | 已完成 | `artifacts/g14_w1_matrix.json`、18 个单元/384 个计量请求、`reports/g14_g19_formal_workloads_quality_observability_report.md` |
| G15 | W3 完整矩阵 | 已完成 | `artifacts/g15_w3_matrix.json`、288 个单元/2,304 个请求、两类 DP route raw |
| G16 | W4 完整矩阵 | 已完成 | `artifacts/g16_w4_matrix.json`、原生 `n=2/4/8/16`、24 个单元/72 个请求组 |
| G17 | FP8 完整质量门槛 | 已完成 | `artifacts/g17_fp8_quality_gate.json`、PPL/生成/logprob/数学/2K–16K retrieval；default 通过、dynamic 失败 |
| G18 | 全部系统指标 | 已完成 | `artifacts/g18_system_observability.json`、精确 recompute plugin、三轮抢占/重算/KV 淘汰与 NVML/Prometheus |
| G19 | 全配置实验方法学 | 已完成 | `artifacts/g19_experiment_methodology.json`、warmup/三轮/mean/std/CI95/commit/依赖/bare-metal/raw |
| G20 | 多模型规模策略 | 已完成 | `artifacts/g20_model_scale_strategy.json`、0.5B/1.5B Single 与 TP2 共 12 次 fresh load、7B–70B 六档逐项 checkpoint 阻塞与 BF16/量化容量下界、`reports/g20_model_scale_strategy_report.md` |
| G21 | GRPO 的 TRL 数值对照 | 已完成 | `artifacts/g21_trl_grpo_reference.json`、TRL 版本/源码 hash、三组 loss/gradient 零误差 |
| G22 | Policy Cache 并发/崩溃压力验证 | 已完成 | `artifacts/g22_policy_cache_fault_injection.json`、三轮 1,565 次 reader 观察/192 次提交、21 个 CAS conflict、9 次硬崩溃、3 次 hash mismatch、96 个 in-flight abort、`reports/g22_policy_cache_fault_injection_report.md` |

## 实施顺序

1. G01–G03：先建立自动决策与搜索基础；
2. G04–G06、G21：已补齐训练后端与数值参考；
3. G07–G08、G10：已完成推理与第一项 RL Stretch 消融；
4. G11–G19 已完成，包括完整 workload、quality、observability 和方法学证据面；
5. G09 已完成双卡 Colocate，G20 已完成可获得模型实测与 7B–70B 容量/阻塞边界；
6. G22 已完成破坏性 fault injection、reader 线性化、hash 门禁与崩溃恢复验收。

## 完成门槛

一个条目只有同时满足以下条件才可勾为 `已完成`：

1. 当前分支存在真实实现，不是教程伪代码；
2. 单元/正确性测试覆盖关键不变量；
3. 需要 GPU 或外部运行时的条目有真实运行 artifact；
4. 原始请求、系统采样与聚合结果可以互相追溯；
5. 报告同时写出收益、代价、失败和不能外推的边界；
6. `tutorials/` 提供零基础复现章节；
7. Git 工作区干净，正式结果绑定实际运行 commit。
