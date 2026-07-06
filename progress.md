# AI Infra 60d Progress

## 2026-07-06 阶段 0：环境与仓库规范

### 已完成

- 建立仓库目录：`training/`、`inference/`、`kernels/`、`benchmarks/`、`reports/`、`scripts/`、`docs/`。
- 采集系统、GPU、CUDA、PyTorch、NCCL、vLLM 版本。
- 生成 `benchmarks/gpu_inventory.md`。
- 生成 `reports/day03_env_report.md`。
- 生成 `benchmarks/nccl_baseline.csv`。
- 建立 `docs/experiment_log_template.md` 实验记录模板。
- 记录完整复现过程到 `implementation.md`。

### 当前真实结果

- 机器：`pisces4`
- OS：Rocky Linux 9.7
- GPU：2 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Driver：580.105.08
- Driver CUDA：13.0
- nvcc CUDA：13.0
- Python：3.13.13
- PyTorch：2.11.0+cu130
- NCCL：2.28.9
- vLLM：not installed

### 注意事项

- 默认 NCCL P2P/CUMEM 路径在第一次 `ALLREDUCE` 会超时。
- 当前可复现 NCCL baseline 使用 `NCCL_P2P_DISABLE=1`。
- 当前机器没有检测到 RTX 4090，因此阶段 0 里“4090 demo”没有在这台机器上验收。
