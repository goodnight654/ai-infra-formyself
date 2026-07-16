# RL_VLLM.md 最终逐项合规审计

## 1. 审计结论

本审计以根目录 [`RL_VLLM.md`](../../RL_VLLM.md) 为唯一规范源，反向检查 KVForge 当前分支
`codex/kvforge-rl-vllm` 的代码、配置、测试、正式 artifact、raw、报告、Dashboard 和教程。

结论：规范中的 M0–M5 主里程碑、E1–E8、Stretch E9–E13、W1–W5、核心模块和全文扩展
G01–G22 均已建立对应实现与证据。`RL_VLLM_COMPLIANCE.md` 的 22 行状态全部为 `已完成`，
最终机器检查由
[`tests/correctness/test_rl_vllm_final_compliance.py`](../tests/correctness/test_rl_vllm_final_compliance.py)
执行。

“完成”不抹掉环境边界：本机没有完整 7B–70B causal-LM checkpoint，因此 G20 对这些档位保存
逐档 blocker 和数学容量边界，而不是伪造运行结果；GPTQ/AWQ 等缺少本地模型格式的路径也保留
capability/blocker 结论。所有专项报告中的负结果继续有效。

## 2. 审计方法

本次没有只相信项目状态文字，而是执行五类检查：

1. 读取规范全部一级/二级/三级标题，建立章节映射；
2. 解析 `RL_VLLM_COMPLIANCE.md`，要求 G01–G22 恰好 22 行且全部为 `已完成`；
3. 对每个 G 条目检查权威 JSON artifact 存在、非空并可解析；
4. 检查 M0–M5 报告、统一 Parquet、raw JSONL、Grafana 和 00–25 教程索引；
5. 重新运行 correctness test 与项目两套 Python 环境的完整测试。

规范没有要求用同一种证据覆盖所有条目。审计继续区分：

- 真实 GPU/vLLM/FSDP/NCCL 实验；
- host control-plane 多进程故障注入；
- 数值 correctness/reference test；
- 数学上界或下界；
- 因缺少 checkpoint/格式而明确记录的环境阻塞。

## 3. 核心技术故事

| `RL_VLLM.md` 核心 | 实现 | 正式证据 | 判定 |
| --- | --- | --- | --- |
| Hardware-Aware Placement | `kvforge/runtime/placement.py` | `artifacts/g01_auto_placement_matrix.json` | 完成 |
| Policy-Versioned KV Cache | `kvforge/kv/policy_version.py`、Policy transaction | M2/M4 与 G22 artifact | 完成 |
| Prefix-Aware 双实例路由 | `kvforge/kv/prefix_router.py`、DP proxy | M2、G15 route raw | 完成 |

Hardware placement 不只是 YAML 手选：G01 会从真实硬件/模型/workload profile 推荐 Single、DP2 或
TP2，并保存拒绝原因。Policy Cache 不只验证 cache salt：G22 又补齐 reader linearization、writer
CAS、in-flight abort、receiver hash mismatch 和 crash recovery。

## 4. 总体架构与模块设计

| 规范模块 | 当前实现面 | 主要证据 |
| --- | --- | --- |
| Hardware Profiler | GPU inventory、拓扑、P2P、NCCL、official nccl-tests | M0 报告与 hardware/NCCL artifacts |
| Model Registry | config/architecture/parameter/KV/quant/runtime capability | model manifest、G03 |
| SFT Engine | Single、DDP、FSDP2、LoRA、QLoRA、compile、resume、profiler | M3、G04–G06 |
| GRPO Engine | vLLM rollout、reward、group advantage、Split/Colocate、resume | M4、G10、G12、G21 |
| Serving Engine | offline、async、OpenAI-compatible、Single/TP/DP | M1、G07–G08、G14–G18 |
| KVBudgetEstimator | 结构化 KV bytes/token 与容量估计 | M2、G02 |
| PolicyVersionManager | version/hash/salt/sync step + durable CAS | M2/M4/G22 |
| PrefixAffinityRouter | prefix、queue、watermark、cost 四项评分 | M2、G15 |
| KVAutoTuner | 约束搜索与候选 raw | G02 |

项目目录也符合规范建议：`configs/`、`kvforge/`、`tests/`、`scripts/`、`artifacts/`、
`benchmarks/`、`reports/`、`figures/`、`dashboards/` 和 `tutorials/` 均存在真实内容。

## 5. 推理侧优化

| 优化 | 覆盖 | 证据 |
| --- | --- | --- |
| Prefix Caching | Off/On、不同共享前缀与并发、cache counter | E3、M2、G15 |
| Chunked Prefill | Off 与 2K/4K/8K/16K budget、长输入 | E6 |
| FP8 KV | BF16/default/dynamic、容量、生成、PPL、logprob、长上下文检索 | E5、G17 |
| CUDA Graph/Compilation | eager/default/O0/O2/O3、隔离启动与稳态 | G07 |
| Speculative Decoding | draft/target、接受率、并发、质量门、负实验 | G08/E11 |

FP8 dynamic scale 在当前模型/运行时下质量失败，作为负候选保留；完成状态不等于所有候选都适合
部署。

## 6. 训练侧优化

| 优化 | 覆盖 | 证据 |
| --- | --- | --- |
| BF16、TF32、SDPA | 配置、训练数值与失败边界 | M3、G06 |
| Gradient Checkpointing/Accumulation | 训练配置与执行路径 | M3 |
| LoRA | SFT/GRPO、merge、resume | M3/M4 |
| QLoRA | NF4、真实 `Linear4bit`、resume/hash/VRAM | G05 |
| DDP/FSDP2 | 单/双 GPU 数值与 profiler | M3、G04、G09 |
| `torch.compile` | eager/compile 数值与 BF16 边界 | G06 |
| TRL reference | 三组 GRPO loss/gradient 零误差 | G21 |
| Triton fused loss | 8 shape、80 timing、真实 Qwen 更新对齐 | G12/E12 |

## 7. RL 系统侧优化

| 优化 | 覆盖 | 证据 |
| --- | --- | --- |
| Split Placement | Trainer/Rollout 分卡、NCCL live sync | M4、E7/E8 |
| Colocate + Sleep | 同卡生命周期、sleep/wake、显存/时间 | M4、G09、E7 |
| Weight Sync | restart、NCCL、IPC、Adapter/Full | E8、G13 |
| Async Rollout | bounded lag、overlap、负部署质量门 | G10/E9 |
| LMCache CPU Offload | GPU eviction、CPU store/retrieve、RSS/带宽 | G11/E10 |
| LoRA Adapter Sync | vLLM 原生 load、merge/hash/token | G13/E13 |
| Policy Cache Transaction | pause/abort、hash、reset、atomic version | M4、G22 |

G09 的双 GPU lifecycle 是 FSDP2 SFT phase 与 TP2 vLLM 分阶段复用，不被误写为双 GPU FSDP2
GRPO；M4 单独提供 GRPO Split/Colocate 证据。

## 8. E1–E13 消融矩阵

| ID | 规范对比 | 证据状态 |
| --- | --- | --- |
| E1 | Transformers Generate vs vLLM | M5 正式完成 |
| E2 | Single vs TP2 vs DP2 | M1/M5 正式完成 |
| E3 | Prefix Cache Off vs On | M5 正式完成 |
| E4 | RR/LQ/Prefix-Affinity | M2/M5 正式完成 |
| E5 | BF16/default FP8/calibrated or dynamic | M5 + G17 正式完成 |
| E6 | Chunked Off 与 token budget | M5 正式完成 |
| E7 | Split vs Colocate + Sleep | M4/M5/G09 正式完成 |
| E8 | Restart vs live sync + cache version | M4/M5/G13/G22 完成 |
| E9 | Sync vs Async Rollout | G10 完成，当前质量门为负 |
| E10 | Prefix-only vs LMCache CPU | G11 完成 |
| E11 | Baseline vs Speculative | G08 完成 |
| E12 | PyTorch vs Triton GRPO Loss | G12 完成 |
| E13 | Full vs LoRA Adapter Sync | G13 完成 |

E1–E8 的统一结果在 `benchmarks/results.parquet`，原始请求在
`benchmarks/raw_requests.jsonl`。Stretch 项使用各自更严格、可追溯的独立 artifact。

## 9. W1–W5 Workload

| Workload | 规范范围 | 当前覆盖 |
| --- | --- | --- |
| W1 | 128/512/2K、并发 1–64 | G14 18-cell 完整矩阵 |
| W2 | 8K/16K/32K long prefill | M5 E6 长 Prefill 扫描 |
| W3 | 512/2K/8K shared prefix、25/50/75/100% | G15 288-cell 完整矩阵 |
| W4 | `n=2/4/8/16` 多生成 | G16 24-cell 原生 `n` 矩阵 |
| W5 | 50% short、30% long、20% shared | M5 三轮 60 请求 |

W1/W3/W4 在后续 formal workload 中补齐全文长度、共享比例和 generation 数；W2/W5 已在 M5
真实请求矩阵覆盖。

## 10. 指标与观测

规范要求的请求和系统指标分别由 M1/M5 与 G18/G19 覆盖：

- TTFT、ITL、TPOT、E2E；
- input/output/total throughput；
- p50/p90/p95/p99；
- Goodput 与 SLO；
- Prefix Cache hit、KV eviction；
- vLLM preemption 和精确 recompute token；
- GPU utilization、VRAM、power；
- NCCL/collective 与 profiler 范围；
- warmup、三次重复、mean/std/CI95、commit、依赖、bare-metal 和 raw provenance。

Grafana 入口是 `dashboards/grafana/kvforge-overview.json`。

## 11. 模型规模策略

G20 先扫描本机 checkpoint inventory，再对实际存在的 Qwen2.5-0.5B/1.5B 运行 Single/TP2 各
三次 fresh load，共 12/12 通过。

对于规范列出的 7B、14B、20B、40B、60B、70B：

- 六档都明确记录 `blocked_missing_checkpoint`；
- 未下载模型、未使用网络、未伪造性能；
- 60B/70B BF16 仅凭纯权重下界即可严格证明单卡物理不可放；
- 7B–40B 只说明纯权重 floor 未排除，不声称 runtime fit；
- FP8/INT8/INT4 只报告 bit-packed floor，不声称实际量化 checkpoint 可加载。

这满足全文审计对“实测或明确环境阻塞”的证据规则，但不等同于在本机实跑 7B–70B 全部模型。

## 12. 演示任务、里程碑与最终产物

数学演示数据存在于：

- `data/sft/math_train.jsonl`；
- `data/rl/math_grpo.jsonl`；
- `kvforge/rl/rewards/`。

M0–M5 对应的报告、artifact、配置和教程均存在。最终产物包括：

- `benchmarks/results.parquet`；
- `reports/inference_report.md`；
- `reports/rl_system_report.md`；
- `reports/ablation_report.md`；
- 10 张项目 figures；
- Grafana Dashboard；
- 00–25 共 26 个顺序教程章节和 troubleshooting 附录。

教程当前总计超过 19,000 行，覆盖环境、公式、命令、预期输出、故障定位、raw 审计和科学边界。

## 13. G01–G22 权威 artifact 清单

| ID | Artifact |
| --- | --- |
| G01 | `artifacts/g01_auto_placement_matrix.json` |
| G02 | `artifacts/g02_kv_autotuner_summary.json` |
| G03 | `artifacts/g03_model_capability_probe.json` |
| G04 | `artifacts/g04_ddp_training.json` |
| G05 | `artifacts/g05_qlora_training.json` |
| G06 | `artifacts/g06_torch_compile_training.json` |
| G07 | `artifacts/g07_vllm_optimization_matrix.json` |
| G08 | `artifacts/g08_speculative_decoding_matrix.json` |
| G09 | `artifacts/g09_fsdp2_tp2_colocate.json` |
| G10 | `artifacts/g10_sync_async_matrix.json` |
| G11 | `artifacts/g11_lmcache_cpu_offload_matrix.json` |
| G12 | `artifacts/g12_triton_grpo_loss_matrix.json` |
| G13 | `artifacts/g13_lora_sync_matrix.json` |
| G14 | `artifacts/g14_w1_matrix.json` |
| G15 | `artifacts/g15_w3_matrix.json` |
| G16 | `artifacts/g16_w4_matrix.json` |
| G17 | `artifacts/g17_fp8_quality_gate.json` |
| G18 | `artifacts/g18_system_observability.json` |
| G19 | `artifacts/g19_experiment_methodology.json` |
| G20 | `artifacts/g20_model_scale_strategy.json` |
| G21 | `artifacts/g21_trl_grpo_reference.json` |
| G22 | `artifacts/g22_policy_cache_fault_injection.json` |

## 14. 自动审计命令

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q \
  tests/correctness/test_g22_artifact.py \
  tests/correctness/test_rl_vllm_final_compliance.py
```

最终 compliance test 检查：

- canonical spec 11 个主章节、W1–W5、M0–M5 仍存在；
- G01–G22 行无遗漏、无重复、状态全完成；
- 22 个权威 artifact 均存在、非空、JSON 可解析；
- M0–M5/最终三报告、Parquet、raw JSONL、Grafana 均存在；
- 教程索引从 00 连续到 25；
- README、PROJECT_STATUS、COMPLIANCE 三个状态面一致；
- 项目状态仍明确保留 G20 和 G22 的环境/科学边界。

## 15. 最终边界与判定

最终完成判定表示：`RL_VLLM.md` 中可在当前项目范围实施的代码、实验、报告和教学面均已建立，
缺少外部 checkpoint 的项已按预声明规则形成明确 blocker。它不表示：

- 所有 7B–70B 模型都已在本机实跑；
- 所有量化格式都有本地 checkpoint；
- 所有负候选都变成正收益；
- 单机结果可以无条件外推到多节点、NFS 或生产公网；
- process crash 等同于真实断电；
- 当前硬件性能是其他机器的通用结论。

在这些边界不被抹去的前提下，本项目可以把全文状态标记为 `已完成`。
