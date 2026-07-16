# KVForge

KVForge 是一个面向单机双 RTX PRO 6000 的 LLM Post-Training Infra 项目。它以
PyTorch FSDP2 和 vLLM 为基础，逐步统一 SFT、GRPO、离线推理、在线 Serving、
GPU 放置、权重同步以及 Policy-Versioned KV Cache 生命周期管理。

本目录是 `RL_VLLM.md` 的独立开发区。旧项目的训练、推理、Triton 与 Kubernetes
成果留在仓库根目录，KVForge 的代码、实验、报告和教程全部收敛在本目录内。

## 当前状态

- 分支：`codex/kvforge-rl-vllm`
- 已完成里程碑：M0–M5 全部主里程碑
- 最终证据：E1–E8、W1–W5、GRPO Split/Colocate、Policy-Versioned Cache
- 全文状态：已完成；M0–M5 与 G01–G22 的逐项证据见
  [RL_VLLM_COMPLIANCE.md](RL_VLLM_COMPLIANCE.md)
- 完整进度与证据：[PROJECT_STATUS.md](PROJECT_STATUS.md)
- 最终逐项合规审计：
  [reports/rl_vllm_final_compliance_audit.md](reports/rl_vllm_final_compliance_audit.md)
- 零基础教程入口：[tutorials/README.md](tutorials/README.md)
- G01–G02 自动放置与 KV 调优报告：
  [reports/g01_g02_auto_placement_tuning_report.md](reports/g01_g02_auto_placement_tuning_report.md)
- G03 Model Registry capability 报告：
  [reports/g03_model_registry_capability_report.md](reports/g03_model_registry_capability_report.md)
- G04–G06/G21 训练扩展与 TRL 数值对照报告：
  [reports/g04_g06_training_extensions_report.md](reports/g04_g06_training_extensions_report.md)
- G07 vLLM CUDA Graph/O0/O2/O3 报告：
  [reports/g07_vllm_optimization_report.md](reports/g07_vllm_optimization_report.md)
- G08 Speculative Decoding/E11 报告：
  [reports/g08_speculative_decoding_report.md](reports/g08_speculative_decoding_report.md)
- G10 同步 GRPO/异步 Rollout E9 报告：
  [reports/g10_async_rollout_report.md](reports/g10_async_rollout_report.md)
- G11 Prefix Cache/LMCache CPU Offload E10 报告：
  [reports/g11_lmcache_cpu_offload_report.md](reports/g11_lmcache_cpu_offload_report.md)
- G12 Triton Fused GRPO Loss E12 报告：
  [reports/g12_triton_grpo_loss_report.md](reports/g12_triton_grpo_loss_report.md)
- G13 LoRA Adapter Sync vs Full Weight Sync E13 报告：
  [reports/g13_lora_adapter_sync_report.md](reports/g13_lora_adapter_sync_report.md)
- G14–G19 完整 workload、FP8 质量门与系统观测报告：
  [reports/g14_g19_formal_workloads_quality_observability_report.md](reports/g14_g19_formal_workloads_quality_observability_report.md)
- G09 双卡 FSDP2 + TP2 vLLM Colocate 报告：
  [reports/g09_dual_gpu_colocate_report.md](reports/g09_dual_gpu_colocate_report.md)
- G20 多模型规模策略报告：
  [reports/g20_model_scale_strategy_report.md](reports/g20_model_scale_strategy_report.md)
- G22 Policy Cache 并发/崩溃故障注入报告：
  [reports/g22_policy_cache_fault_injection_report.md](reports/g22_policy_cache_fault_injection_report.md)

## 五分钟起步

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
python -m pip install -e .

kvforge hardware profile \
  --output-dir artifacts \
  --extra-python ../.venv-vllm/bin/python

kvforge model inspect \
  --model-path ../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/REPLACE_ME \
  --output artifacts/model_manifest.json

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q
```

双卡 NCCL Collective 基线：

```bash
NCCL_P2P_DISABLE=1 python -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  -m kvforge.hardware.nccl_bench \
  --output artifacts/nccl_bandwidth.json \
  --collectives all_reduce all_gather broadcast
```

这里显式设置 `NCCL_P2P_DISABLE=1`，因为当前主机此前已经复现默认
P2P/CUMEM 路径在第一次 collective 超时。失败事实与可用回退都必须保留，不能只
展示成功结果。

M0 已同时运行固定 commit 的 NVIDIA `nccl-tests`：

```bash
bash scripts/build_nccl_tests.sh
python scripts/run_official_nccl_tests.py
```

阶段报告见 [reports/m0_hardware_environment_report.md](reports/m0_hardware_environment_report.md)。

M1 Single/TP2/DP2 一键实测：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m1_matrix.py \
  --configs configs/serve/qwen_single.yaml configs/serve/qwen_tp2.yaml configs/serve/qwen_dp2.yaml \
  --concurrency 1 8 32 --input-len 128 --output-len 64
python scripts/render_m1_report.py
```

报告见 [reports/m1_unified_serving_report.md](reports/m1_unified_serving_report.md)。

M2 三种 KV 路由与 Policy Version 一键实测：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m2_kv_control.py
python scripts/render_m2_report.py
```

报告见 [reports/m2_kv_control_plane_report.md](reports/m2_kv_control_plane_report.md)。

M3 单卡/FSDP2 SFT 与 resume 一键验收：

```bash
python scripts/run_m3_training_matrix.py
python scripts/render_m3_report.py
```

报告见 [reports/m3_training_framework_report.md](reports/m3_training_framework_report.md)。

M4 GRPO Split/Colocate、权重同步与 Cache Version 验收：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m kvforge.cli.main rl \
  --algorithm grpo \
  --config configs/rl/qwen_grpo_split.yaml \
  --max-steps 1
python scripts/render_m4_report.py
```

正式报告见 [reports/m4_grpo_weight_sync_report.md](reports/m4_grpo_weight_sync_report.md)，
完整启停与 resume 流程见 [tutorials/09_end_to_end_demo.md](tutorials/09_end_to_end_demo.md)。

M5 消融矩阵与最终交付物：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m5_ablation_matrix.py
python scripts/render_m5_reports.py
../.venv-vllm/bin/python scripts/write_m5_parquet.py
```

最终入口：

- [reports/inference_report.md](reports/inference_report.md)
- [reports/rl_system_report.md](reports/rl_system_report.md)
- [reports/ablation_report.md](reports/ablation_report.md)
- [dashboards/grafana/README.md](dashboards/grafana/README.md)
- `benchmarks/results.parquet`：136 行、52 列统一实验表；
- `benchmarks/raw_requests.jsonl`：1,424 行请求/rollout 证据。

G01 自动放置与 G02 KV 自动调参：

```bash
python scripts/run_auto_placement_matrix.py
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_kv_autotuner.py \
  --config configs/serve/qwen_single.yaml --port 8270 \
  --input-len 512 --output-len 128 --concurrency 8 --requests 16 \
  --gpu-memory-utilization 0.20 0.25 \
  --max-num-seqs 64 128 --max-num-batched-tokens 4096 8192 \
  --block-size 16 --kv-cache-dtype auto --chunked-prefill 1 --prefix-caching 1
```

原理、结果解读与安全清理见
[tutorials/10_auto_placement_and_kv_tuning.md](tutorials/10_auto_placement_and_kv_tuning.md)。

G03 当前 vLLM 能力与真实模型 load smoke：

```bash
env -u LD_LIBRARY_PATH python -m kvforge.cli.main model probe \
  --model-path /absolute/path/to/model-snapshot \
  --runtime-python ../.venv-vllm/bin/python \
  --run-load-smoke --max-model-len 128 --gpu-memory-utilization 0.10 \
  --output artifacts/g03_model_capability_probe.json
```

字段解释和 manifest 合并见 [tutorials/11_model_capability_probe.md](tutorials/11_model_capability_probe.md)。

G04–G06 DDP、QLoRA 与编译训练正式矩阵：

```bash
python -m pip install -e '.[qlora,trl-reference]'
NCCL_P2P_DISABLE=1 python scripts/run_training_extensions.py
python scripts/run_trl_grpo_reference.py
```

结果分别写入 `artifacts/g04_ddp_training.json`、`g05_qlora_training.json`、
`g06_torch_compile_training.json` 和 `g21_trl_grpo_reference.json`。G06 正式门槛使用 FP32；
BF16 compile 的数值失败独立保留，不能从 FP32 结果外推。完整概念、逐项命令和故障诊断见
[tutorials/12_training_extensions.md](tutorials/12_training_extensions.md) 与
[tutorials/13_grpo_trl_reference.md](tutorials/13_grpo_trl_reference.md)。

G07 eager/default CUDA Graph/O0/O2/O3 隔离编译缓存矩阵：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g07_optimization_matrix.py --rounds 3
jq -e '.pass == true and .matrix_complete == true' \
  artifacts/g07_vllm_optimization_matrix.json
```

正式矩阵包含 15 次独立进程启动、15 个无预热首请求和 240 个稳态请求。每个 graph variant
使用独立 `VLLM_CACHE_ROOT`，区分空缓存首次编译与缓存后重启。详细原理、artifact 字段和安全
续跑见
[tutorials/14_vllm_cuda_graph_and_optimization_levels.md](tutorials/14_vllm_cuda_graph_and_optimization_levels.md)。

G08 baseline/Spec1/Spec3/Spec5 低/高并发矩阵：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g08_speculative_matrix.py
jq -e '.pass == true and .matrix_complete == true and .actual_run_count == 24' \
  artifacts/g08_speculative_decoding_matrix.json
```

正式矩阵固定同一 V1 model runner，完成 480 个计量请求和 96 个 warmup；接受率从 vLLM
Prometheus counter 的计量窗口差值计算，16 个标准答案质量任务用于回归 gate。当前 0.5B
draft + 1.5B target 在并发 1/16 均未加速，该负结果与第一次 model-runner 混杂失败均保留。
完整原理、逐字段检查和故障定位见
[tutorials/15_speculative_decoding_from_zero.md](tutorials/15_speculative_decoding_from_zero.md)。

G10 同步 GRPO 与 bounded asynchronous rollout 正式矩阵：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g10_async_rollout_matrix.py
jq -e '.experiment_complete == true and .matrix_complete == true' \
  artifacts/g10_sync_async_matrix.json
```

正式矩阵每轮都重启 GPU1 vLLM，完成同步/异步各 3 轮、共 24 个 optimizer step。异步 lag
被限制为一步并使用生成时 vLLM token/log-prob；权重 hash、cache reset 和双 GPU NVML 全部
通过。当前异步 step/s 下降 6.10%，exact-answer 下降 27.08 个百分点，因此
`deployment_gate_pass=false`，默认仍使用同步。完整原理与负结果解释见
[tutorials/16_async_rollout_from_zero.md](tutorials/16_async_rollout_from_zero.md)。

G11 Prefix-only 与 LMCache CPU Offload 正式矩阵：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g11_lmcache_matrix.py
jq -e '.pass == true and (.validation_failures | length) == 0' \
  artifacts/g11_lmcache_cpu_offload_matrix.json
```

正式矩阵用 21 个互异的 7,168-token 前缀把 150,528-token 工作集压到实测
128,192-token GPU KV 容量之外，每个 variant 运行 3 次独立冷启动。Prefix-only 回访缓存为
0，LMCache CPU 回访为 7,167/7,168 external hit；CPU store/retrieve 有效带宽均值为
17.10/22.04 GB/s，回访 TTFT 加速 1.57×。同时保留冷启动 +22.88%、整段 workload +13.83%
和约 1.946 GB 额外进程树 RSS 的代价。完整复现、字段解释和首次 RSS 方法学失败见
[tutorials/17_lmcache_cpu_offload_from_zero.md](tutorials/17_lmcache_cpu_offload_from_zero.md)。

G12 PyTorch GRPO Loss 与 Triton Fused Loss 正式矩阵：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_triton_loss_matrix.py
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/correctness/test_g12_artifact.py
```

正式微基准覆盖 8 种 FP32 log-prob shape、每个 backend/case 5 个 timing repeat，共 80 条 raw
记录。loss/metrics/current-log-prob gradient 全部通过；预热 forward+backward 加速 1.61×–2.17×，
stress case 增量 peak allocated 显存减少 21,493,760 bytes。两条全新真实 Qwen 进程还验证同一
rollout/reward 下 96 个 LoRA tensor 更新和最终 hash 完全一致。首次 JIT、两次失败尝试和 FP32
支持边界均保留，完整推导与复现见
[tutorials/18_triton_grpo_loss_from_zero.md](tutorials/18_triton_grpo_loss_from_zero.md)。

G13 LoRA Adapter Sync 与 Full Weight Sync 正式矩阵：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g13_lora_sync_matrix.py
env -u LD_LIBRARY_PATH python -m pytest -q \
  tests/correctness/test_g13_artifact.py
```

正式矩阵启动 Adapter/Full 各 3 个 fresh vLLM server。Adapter 使用原生动态 PEFT
`load_inplace`，Full 使用 dense NCCL checkpoint transfer；接收 hash、48 层 merge 和 96 个配对
生成 token 全部通过。Adapter logical payload 为 2,162,688 B，Full 为 988,065,536 B，比例
456.87×；操作同步中位为 15.13/64.74 ms，当前共享文件系统部署下 Adapter 快 4.278×。
两条路径 transport 不同，机器还有外部长驻 co-tenant，不能把该比值外推为通用网络或独占 GPU
结论。完整原理、BF16 logprob 边界与两次失败审计见
[tutorials/19_lora_adapter_sync_from_zero.md](tutorials/19_lora_adapter_sync_from_zero.md)。

## 目录约定

```text
kvforge/
├── configs/       # 模型、Serving、训练、RL 和 benchmark 配置
├── kvforge/       # Python 包
├── tests/         # unit/correctness/distributed/performance 分层测试
├── artifacts/     # 环境、硬件、模型注册与运行状态
├── benchmarks/    # 请求级原始数据和聚合后的实验数据
├── reports/       # M0-M5 的结论、限制和复现入口
├── figures/       # 由原始结果生成的图
├── dashboards/    # Grafana 等观测配置
└── tutorials/     # 面向零基础读者的完整教程
```

## 证据规则

1. 代码可运行不等于实验已完成；只有保存了命令、版本、原始数据和结果才算实测。
2. 模拟器或单元测试只能证明逻辑正确性，不能替代双卡/vLLM/FSDP2 性能证据。
3. 报告里的数值必须能追溯到 `artifacts/` 或 `benchmarks/`。
4. M0–M5、G01–G22（含 Stretch E9/E10/E11/E12/E13）均已有独立证据；
   全文完成状态和不能外推的边界以 `RL_VLLM_COMPLIANCE.md` 及各专项报告为准。
