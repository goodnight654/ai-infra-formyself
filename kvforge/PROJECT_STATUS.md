# KVForge 项目状态

最后更新：2026-07-17

## 总体验收

总项目状态：**已完成**。M0–M5 主里程碑和 `RL_VLLM.md` 全文 G01–G22 均已实现、实测并
建立报告/教程证据；逐项矩阵见 [RL_VLLM_COMPLIANCE.md](RL_VLLM_COMPLIANCE.md)，最终反向
审计见 [reports/rl_vllm_final_compliance_audit.md](reports/rl_vllm_final_compliance_audit.md)。

| 里程碑 | 状态 | 当前证据 |
| --- | --- | --- |
| M0 硬件与环境基线 | 已完成 | 硬件清单、PyTorch/NCCL 三轮稳定性、官方 nccl-tests、TP2 vLLM smoke |
| M1 统一推理与压测 | 已完成 | serve/infer/bench、Single/TP2/DP2、JSONL/Parquet、NVML、真实 9 组矩阵 |
| M2 KV Control Plane | 已完成 | 144 个真实请求、三种路由、Prometheus 命中、Policy 隔离与 Reset |
| M3 SFT/FSDP2 训练 | 已完成 | Single/FSDP2 逐步 Loss=0 差异、双模式 resume hash、Profiler、显存/吞吐 |
| M4 GRPO 与权重同步 | 已完成 | Split/Colocate、5 次 receiver hash、Resume、NCCL/IPC、Sleep、Policy Cache |
| M5 消融与最终报告 | 第一版已完成 | E1–E8、W1–W5 场景覆盖、1,424 条请求、统一 Parquet、三份报告、六张图与 Grafana |

## M0 检查清单

- [x] 建立独立分支和 `kvforge/` 开发目录。
- [x] 建立独立 `tutorials/` 教程目录。
- [x] 实现可测试的硬件/环境采集器。
- [x] 实现 PyTorch/NCCL all-reduce、all-gather、broadcast 基准程序。
- [x] 实现本地 Hugging Face 模型结构与 KV 容量检查器。
- [x] 生成当前主机 `artifacts/hardware_manifest.json`。
- [x] 生成 `artifacts/environment.lock`。
- [x] 生成 `artifacts/nccl_bandwidth.json` 并确认三种 collective 三轮稳定。
- [x] 构建固定 commit 的 NVIDIA `nccl-tests` 并运行三种官方 benchmark。
- [x] 对本地 Qwen2.5-0.5B 执行双卡 vLLM TP=2 smoke test。
- [x] 记录默认 P2P 与 vLLM custom all-reduce 的可复现超时。
- [x] 验证 `NCCL_P2P_DISABLE=1` 与关闭 custom all-reduce 的稳定回退。
- [x] 完成 M0 报告并通过阶段验收。

M0 报告：[reports/m0_hardware_environment_report.md](reports/m0_hardware_environment_report.md)。

## M1 检查清单

- [x] 定义统一模型与 Serving 配置 schema。
- [x] 实现 `kvforge serve`、`kvforge infer`、`kvforge bench`。
- [x] 支持 Single、TP=2 和双独立 Replica DP=2 的生命周期管理。
- [x] 保存请求级 JSONL/Parquet 与 NVML 时序采样。
- [x] 统一计算 TTFT、ITL、TPOT、E2E、吞吐与 Goodput。
- [x] 完成 9 组、288 个正式请求，failed=0。
- [x] 自动生成吞吐—延迟曲线并完成 M1 报告。

M1 报告：[reports/m1_unified_serving_report.md](reports/m1_unified_serving_report.md)。

## M2 检查清单

- [x] 实现 `KVBudgetEstimator` 并用 vLLM profiling 校准。
- [x] 实现持久化 `PolicyVersionManager`、weight hash 和 cache salt。
- [x] 实现 Round-Robin、Least-Queue、Prefix-Affinity 三种路由。
- [x] 评分同时考虑 prefix affinity、queue、KV 水位和请求成本。
- [x] 暴露路由决策、版本、命中代理指标和 Prometheus 指标。
- [x] 验证 Policy 更新后旧版本 prefix 不能命中。
- [x] 用共享前缀 workload 实测三种路由并完成 M2 报告。

M2 报告：[reports/m2_kv_control_plane_report.md](reports/m2_kv_control_plane_report.md)。

## M3 检查清单

- [x] 实现 `kvforge train --algorithm sft`。
- [x] 支持 Single GPU 与真实 composable FSDP2（24 层 + root shard）。
- [x] 支持 BF16、Fused AdamW 与 Activation Checkpointing。
- [x] 实现 q_proj/v_proj 原生 LoRA，冻结 base 并审计 trainable 参数。
- [x] 实现 adapter-only PyTorch Distributed Checkpoint 保存与恢复。
- [x] Single/FSDP2 各自完成 step 2 保存、恢复到 step 4。
- [x] 四步 Loss 最大绝对差为 0，最终 adapter hash 相同。
- [x] 记录 unique/compute token/s、peak allocated/reserved VRAM 与 NCCL Profiler。
- [x] 完成 M3 报告与零基础教程。

M3 报告：[reports/m3_training_framework_report.md](reports/m3_training_framework_report.md)。

## M4 检查清单

- [x] 实现 `kvforge rl --algorithm grpo`、Reward plugins、Group Advantage 与 clipped Loss。
- [x] 支持 vLLM Rollout 和可审计 token ids/reward components replay。
- [x] Split 模式完成 4 个 optimizer steps，NCCL 每次 sender/receiver hash 一致。
- [x] Colocate 模式完成 CUDA IPC + Sleep Level 2 + partial wake。
- [x] 固定探针在 step 0 → 1 发生预期格式变化。
- [x] Policy Version v0 → v4、四个唯一 cache salt、每步 Prefix Cache Reset。
- [x] 从 step 1 checkpoint 恢复到 step 4，trainable hash 一致。
- [x] 独立 Sleep probe 验证 Level 1/2 均释放约 12,056 MiB。
- [x] 完成 M4 报告和两章零基础教程，并保留非单调 reward 与失败边界。

M4 报告：[reports/m4_grpo_weight_sync_report.md](reports/m4_grpo_weight_sync_report.md)。

## M5 检查清单

- [x] E1 比较 Transformers 与并发 vLLM rollout，并完成完整形状 warmup 与五轮重复。
- [x] E2 复用同一正式模型/主机的 Single、TP2、DP2 请求级证据。
- [x] E3 扫描 Prefix Cache Off/On、128–2,048 shared prefix、并发 1/8。
- [x] E4 量化 Round-Robin、Least-Queue、Prefix-Affinity 的命中、尾延迟与热点。
- [x] E5 实测 BF16、FP8 default、FP8 dynamic 的容量、吞吐与确定性质量 gate。
- [x] E6 扫描 Chunked Prefill Off、2K/4K/8K/16K budget 与 8K/16K/32K 输入。
- [x] E7 比较 Split、Colocate + Sleep 和 Colocate No-Sleep 的 rollout/sync/lifecycle。
- [x] E8 比较 Restart、NCCL/IPC live sync，并验证 Policy-Versioned Cache transaction。
- [x] W1–W5 已有短对话、长 Prefill、共享前缀、GRPO 多样本和 50/30/20 混合场景覆盖。
- [x] W1/W3/W4 已按 `RL_VLLM.md` 补齐所有长度、共享比例和 generation 数矩阵。
- [x] 生成 `benchmarks/results.parquet`（136×52）和 `raw_requests.jsonl`（1,424 行）。
- [x] 完成三份最终报告、六张 M5 图、Grafana dashboard 与十章零基础教程。
- [x] 保留 FP8 dynamic 质量失败、非单调 reward、路由热点和 Chunked Prefill 反例。

最终报告：

- [reports/inference_report.md](reports/inference_report.md)
- [reports/rl_system_report.md](reports/rl_system_report.md)
- [reports/ablation_report.md](reports/ablation_report.md)

## 全文开发验收

以下类别按独立证据逐项验收；不能从 M0–M5 第一版状态中自动推导为已实现：

- [x] 自动 Hardware-Aware Placement 与 `KVAutoTuner`；
- [x] 完整 Model capability probe：版本/架构/GPU/FP8/AWQ/GPTQ 与真实 BF16 load smoke；
- [x] DDP、QLoRA、`torch.compile` 与 TRL GRPO 数值对照；
- [x] CUDA Graph/O0–O3、Speculative Decoding/E11 与异步 Rollout/E9 已完成；
- [x] LMCache CPU Offload/E10、Triton Fused GRPO Loss/E12 与 LoRA Adapter Sync/E13 已完成；
- [x] W1/W3/W4 全矩阵、FP8 长上下文质量 gate、全部系统指标；
- [x] 双卡 FSDP2 + TP2 vLLM Colocate 三轮真实分阶段复用、Sleep、双卡显存、step timeline 与 shard hash；
- [x] 多模型规模边界：0.5B/1.5B Single/TP2 共 12 次 fresh load，7B–70B 逐档记录 checkpoint 阻塞与容量下界；
- [x] Policy Cache fault injection：三轮 reader 线性化、writer CAS、receiver hash mismatch、in-flight abort 与 9 次硬崩溃恢复。

每一项的 ID、验收 artifact 和顺序统一维护在
[RL_VLLM_COMPLIANCE.md](RL_VLLM_COMPLIANCE.md)。

G01–G02 报告：[reports/g01_g02_auto_placement_tuning_report.md](reports/g01_g02_auto_placement_tuning_report.md)，
零基础复现见 [tutorials/10_auto_placement_and_kv_tuning.md](tutorials/10_auto_placement_and_kv_tuning.md)。

G03 报告：[reports/g03_model_registry_capability_report.md](reports/g03_model_registry_capability_report.md)，
零基础复现见 [tutorials/11_model_capability_probe.md](tutorials/11_model_capability_probe.md)。

G04–G06/G21 报告：
[reports/g04_g06_training_extensions_report.md](reports/g04_g06_training_extensions_report.md)。
DDP、QLoRA、编译训练的零基础复现见
[tutorials/12_training_extensions.md](tutorials/12_training_extensions.md)，GRPO 对 TRL 数值对照见
[tutorials/13_grpo_trl_reference.md](tutorials/13_grpo_trl_reference.md)。G06 的通过支持域为 FP32；
两条 BF16 compile 数值失败作为限制保留，不能外推为 BF16 已通过。

G07 报告：[reports/g07_vllm_optimization_report.md](reports/g07_vllm_optimization_report.md)，
零基础复现见
[tutorials/14_vllm_cuda_graph_and_optimization_levels.md](tutorials/14_vllm_cuda_graph_and_optimization_levels.md)。
正式矩阵完成 5 个 variant × 3 次独立启动；default/O2/O3 使用各自隔离的编译 cache，并分别
验证第一轮 build、后两轮 hit。当前 vLLM 0.25.1 的 default 为 O2，且 O2/O3 配置相等。

G08 报告：[reports/g08_speculative_decoding_report.md](reports/g08_speculative_decoding_report.md)，
零基础复现见 [tutorials/15_speculative_decoding_from_zero.md](tutorials/15_speculative_decoding_from_zero.md)。
正式矩阵使用 0.5B draft/1.5B target，完成 baseline/Spec1/Spec3/Spec5 × 并发 1/16 × 3 轮，
480 个计量请求失败为 0。16 题质量套件所有 variant 均为 13/16 且与 baseline 答案完全一致；
当前组合在两个并发档都未加速，按真实负结果报告。第一次 V2/V1 model-runner 混杂矩阵独立
保留，未覆盖正式证据。

G10 报告：[reports/g10_async_rollout_report.md](reports/g10_async_rollout_report.md)，零基础复现见
[tutorials/16_async_rollout_from_zero.md](tutorials/16_async_rollout_from_zero.md)。正式矩阵完成
同步/异步各 3 次、每次 4 个真实 optimizer step；同步 lag 均为 `[0,0,0,0]`，异步均为
`[0,1,1,1]`，24 次 receiver hash 全部一致。异步发生约 0.277 秒/轮的真实 rollout/trainer
重叠，但 step/s 下降 6.10%，exact-answer 从 72.92% 降到 45.83%，因此实验完整而部署门失败，
默认仍使用同步 GRPO。第一次 artifact 相对路径重复解析失败也单独保留。

G11 报告：[reports/g11_lmcache_cpu_offload_report.md](reports/g11_lmcache_cpu_offload_report.md)，
零基础复现见
[tutorials/17_lmcache_cpu_offload_from_zero.md](tutorials/17_lmcache_cpu_offload_from_zero.md)。
正式矩阵完成 Prefix-only/LMCache CPU 各 3 次独立冷启动；150,528-token 工作集超过实测
128,192-token GPU KV 容量。Prefix-only 回访三轮均为 0 cached token，LMCache 三轮均为
7,167/7,168 external cached token，并从 CPU 完整取回 7,168 token。回访 TTFT 提升 1.57×，但
冷启动、CPU RSS 和整段一次性写入工作负载均有代价。首次 process-group RSS 采样方法失败被
单独保留，不作为正式证据。

G12 报告：[reports/g12_triton_grpo_loss_report.md](reports/g12_triton_grpo_loss_report.md)，
零基础复现见
[tutorials/18_triton_grpo_loss_from_zero.md](tutorials/18_triton_grpo_loss_from_zero.md)。正式 CUDA
矩阵覆盖 8 种 FP32 log-prob shape、80 条原始 timing；loss/metric/gradient 全部通过严格数值门，
预热 forward+backward 加速为 1.61×–2.17×，四个大 shape 中位加速 2.13×，增量 allocated
显存节省中位数 5,374,720 bytes。真实 Qwen 单步 A/B 使用相同 8 条 rollout/reward，96 个 LoRA
tensor 更新完全一致。首次相对 provenance 路径错误和 BF16 base/FP32 LoRA 推理 dtype 错误均
独立保留；单步 Triton 首次 JIT 更慢不作为性能门，也不外推为端到端 GRPO 已加速。

G13 报告：[reports/g13_lora_adapter_sync_report.md](reports/g13_lora_adapter_sync_report.md)，
零基础复现见
[tutorials/19_lora_adapter_sync_from_zero.md](tutorials/19_lora_adapter_sync_from_zero.md)。正式矩阵用
Adapter/Full 各 3 次 fresh vLLM server；Adapter 的 96 个 receiver A/B tensor 与 Full 的 170 个
physical tensor hash 全部匹配，48/48 LoRA module merge 精确。Adapter logical payload 为
2,162,688 B，Full 为 988,065,536 B，缩小 456.87×；操作同步中位 15.13 ms 对 64.74 ms。两路
token/text 100% 一致，BF16 selected-token logprob mean/max 差异在预声明 0.035/0.12 envelope
内。共存服务 OOM 与原始 0.02 数值门失败均单独保留；shared-filesystem Adapter load 与 NCCL
不是同 transport。

G14–G19 报告：
[reports/g14_g19_formal_workloads_quality_observability_report.md](reports/g14_g19_formal_workloads_quality_observability_report.md)。
正式矩阵全部绑定 `47f83185d701cfbc4102dcfe3d6f4d37d81ed38a`：G14 18 个单元、G15
288 个单元、G16 24 个单元、G17 9 次质量套件、G18 3 次压力，共 2,808 行 serving request
raw，失败为 0。默认 FP8 KV 三轮通过预声明质量门；动态 scale 三轮均严重退化，作为负候选保留。
G18 通过 vLLM 官方 stat-logger plugin 精确导出 `preempted_queries-preempted_hits`，三轮均捕获
247,185 个重算 token；旧 prompt-counter 估算失败独立保留。零基础复现分为
[tutorials/20_formal_w1_w3_w4_workloads_from_zero.md](tutorials/20_formal_w1_w3_w4_workloads_from_zero.md)、
[tutorials/21_fp8_kv_quality_gate_from_zero.md](tutorials/21_fp8_kv_quality_gate_from_zero.md) 和
[tutorials/22_system_observability_and_methodology_from_zero.md](tutorials/22_system_observability_and_methodology_from_zero.md)。

G09 报告：[reports/g09_dual_gpu_colocate_report.md](reports/g09_dual_gpu_colocate_report.md)，零基础复现见
[tutorials/23_dual_gpu_colocate_from_zero.md](tutorials/23_dual_gpu_colocate_from_zero.md)。正式实验三轮
均在同两张物理 GPU 上依次执行 TP=2 vLLM、Level-1 Sleep、world-size=2 composable FSDP2 和
Wake；每张卡平均释放约 9.7 GiB，两个 TP shard 组合 hash 与固定生成 token 前后完全一致。
Level-2 无 reload/transfer 会丢失权重的失败独立保留，不能直接 Wake 后继续推理。

G20 报告：[reports/g20_model_scale_strategy_report.md](reports/g20_model_scale_strategy_report.md)，零基础复现见
[tutorials/24_model_scale_strategy_from_zero.md](tutorials/24_model_scale_strategy_from_zero.md)。正式矩阵对
Qwen2.5-0.5B/1.5B 的 Single 与 TP2 各执行三次 fresh load，12/12 单元固定 token/text 一致；
7B、14B、20B、40B、60B、70B 六档均保存本机缺少完整 checkpoint 的明确阻塞，另以物理显存和
纯权重下界严格证明 60B/70B BF16 单卡不可放。量化数值仅为容量下界，不冒充真实 load 结果。

G22 报告：[reports/g22_policy_cache_fault_injection_report.md](reports/g22_policy_cache_fault_injection_report.md)，
零基础复现见
[tutorials/25_policy_cache_fault_injection_from_zero.md](tutorials/25_policy_cache_fault_injection_from_zero.md)。
正式三轮累计 1,565 次跨进程 reader 观察、192 次正常提交、21 个 CAS conflict、9 次
`os._exit(91)` 硬崩溃、3 次 receiver hash mismatch 和 96 个 in-flight abort，全部通过；
结果只证明本机合作式文件锁和 process-crash 控制面，不外推为 NFS、断电或真实 vLLM abort 性能。

## 当前已知机器约束

- 当前主机为双 RTX PRO 6000 Blackwell。
- M0 实测确认默认 NCCL P2P/CUMEM 路径在首次 all-reduce 超时；稳定回退为
  `NCCL_P2P_DISABLE=1`，三种 collective 与官方 nccl-tests 均已有证据。
- 根目录的 `.venv-vllm` 是既有隔离推理环境；KVForge M0 会记录它的真实版本，
  但不会把整个虚拟环境提交到 Git。
