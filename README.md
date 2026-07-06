# AI Infra 60d 实验仓库

这个仓库用于按 `plan.md` 记录 AI Infra 训练、推理、GPU profiling 和 benchmark 学习实验。

## 当前状态

阶段 0 环境测量已完成：

- 环境报告：[reports/day03_env_report.md](reports/day03_env_report.md)
- GPU inventory：[benchmarks/gpu_inventory.md](benchmarks/gpu_inventory.md)
- NCCL all-reduce baseline：[benchmarks/nccl_baseline.csv](benchmarks/nccl_baseline.csv)
- 复现记录：[implementation.md](implementation.md)

## 复现命令

```bash
python scripts/collect_env.py --out-dir .
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  scripts/nccl_baseline.py \
  --output benchmarks/nccl_baseline.csv \
  --dtype float32 \
  --numel 262144 1048576 4194304 16777216 \
  --warmup 10 \
  --repeat 50 \
  --dist-timeout-sec 60
python -m unittest tests/test_collect_env.py tests/test_nccl_baseline.py
```
