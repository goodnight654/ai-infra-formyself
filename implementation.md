# 阶段 0 测量实施记录

记录日期：2026-07-06  
仓库：`/home/wenlong/llmads/infra-formyself`  
执行分支：`codex/stage0-measurements`  
基准 commit：`88bd7a8`

## 0. 范围说明

本次按 `plan.md` 完成阶段 0 可直接执行的环境测量和基线测量。

已完成：

- GPU / Driver / CUDA / PyTorch / NCCL / vLLM / OS / Python 版本测量。
- GPU inventory 报告。
- 双卡 PyTorch/NCCL all-reduce baseline。
- 仓库目录和实验记录模板。

未完成且原因明确：

- 4090 demo：当前机器只检测到 2 x RTX PRO 6000 Blackwell，没有检测到 RTX 4090。
- 阶段 1 以后 benchmark：计划要求先实现训练、推理、Triton 项目，本次不能伪造后续阶段结果。

## 1. 仓库结构

代码/命令：

```bash
mkdir -p scripts tests benchmarks reports docs training inference kernels
```

实际结果：

```text
training/
inference/
kernels/
benchmarks/
reports/
scripts/
docs/
progress.md
README.md
implementation.md
```

## 2. 环境采集脚本

代码文件：

```text
scripts/collect_env.py
tests/test_collect_env.py
```

测试命令：

```bash
python -m unittest tests/test_collect_env.py tests/test_nccl_baseline.py
```

实际结果：

```text
Ran 4 tests in 0.000s
OK
```

测量命令：

```bash
python scripts/collect_env.py --out-dir .
```

产物：

```text
benchmarks/env_snapshot.json
benchmarks/gpu_inventory.md
reports/day03_env_report.md
```

实际环境结果：

| 项目 | 实际结果 |
| --- | --- |
| hostname | pisces4 |
| OS | Rocky Linux 9.7 (Blue Onyx) |
| kernel | 5.14.0-570.17.1.el9_6.x86_64 |
| Python | 3.13.13 |
| conda env | base |
| GPU 数量 | 2 |
| GPU 型号 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| 单卡显存 | 97887 MiB in nvidia-smi, 94.97 GiB in PyTorch |
| Driver | 580.105.08 |
| Driver CUDA | 13.0 |
| nvcc CUDA | 13.0 |
| nvidia-smi path | /usr/bin/nvidia-smi |
| nvcc path | /usr/local/cuda/bin/nvcc |
| nccl command | not found |
| PyTorch | 2.11.0+cu130 |
| torch.cuda.is_available | True |
| torch CUDA | 13.0 |
| NCCL | 2.28.9, from `torch.cuda.nccl.version()` |
| vLLM | not installed |

补充说明：

```text
NCCL 通常没有 `nccl --version` 这个通用命令。
本记录里的 NCCL 版本来自 PyTorch 运行时：
python -c "import torch; print(torch.cuda.nccl.version())"
```

如果交互终端里 `nvcc --version` 显示 `command not found`，但机器上 CUDA 安装在 `/usr/local/cuda`，可以用：

```bash
/usr/local/cuda/bin/nvcc --version
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
```

## 3. NCCL baseline 脚本

代码文件：

```text
scripts/nccl_baseline.py
tests/test_nccl_baseline.py
```

### 3.1 默认 NCCL P2P 路径诊断

诊断命令：

```bash
timeout 90 env NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL \
  torchrun --standalone --nproc_per_node=2 \
  scripts/nccl_baseline.py \
  --output benchmarks/nccl_baseline.csv \
  --dtype float32 \
  --numel 1 \
  --warmup 1 \
  --repeat 1 \
  --dist-timeout-sec 30 \
  --verbose
```

实际结果：

```text
rank=0 local_rank=0 before init_process_group
rank=1 local_rank=1 before init_process_group
rank=1 after init_process_group
rank=0 after init_process_group
running all_reduce numel=1
NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM
NCCL INFO Channel 00/0 : 1[1] -> 0[0] via P2P/CUMEM
Watchdog caught collective operation timeout:
WorkNCCL(SeqNum=1, OpType=ALLREDUCE, NumelIn=1, NumelOut=1, Timeout(ms)=30000)
```

结论：

```text
init_process_group 成功，第一次 ALLREDUCE 超时。
默认 NCCL P2P/CUMEM 路径在当前环境不可用或不稳定。
```

### 3.2 禁用 P2P 后的可复现 baseline

测量命令：

```bash
timeout 120 env NCCL_P2P_DISABLE=1 \
  torchrun --standalone --nproc_per_node=2 \
  scripts/nccl_baseline.py \
  --output benchmarks/nccl_baseline.csv \
  --dtype float32 \
  --numel 262144 1048576 4194304 16777216 \
  --warmup 10 \
  --repeat 50 \
  --dist-timeout-sec 60
```

实际结果：

```text
wrote benchmarks/nccl_baseline.csv
```

CSV 内容：

| numel | bytes | avg_ms | bus_bandwidth_gbps | NCCL_P2P_DISABLE | status |
| ---: | ---: | ---: | ---: | --- | --- |
| 262144 | 1048576 | 0.085005 | 24.670983 | 1 | ok |
| 1048576 | 4194304 | 0.281525 | 29.797058 | 1 | ok |
| 4194304 | 16777216 | 1.076515 | 31.169501 | 1 | ok |
| 16777216 | 67108864 | 4.211701 | 31.867817 | 1 | ok |

## 4. 阶段 0 验收状态

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| GitHub 仓库已创建 | 未验证 | 本地仓库存在，但没有执行远程 GitHub 创建 |
| 三个 conda 环境已规划或创建 | 已规划 | `plan.md` 已规划 `ai-train` / `ai-infer` / `ai-kernel` |
| 能在 4090 上运行 PyTorch CUDA demo | 未验证 | 当前机器未检测到 RTX 4090 |
| 能在 Pro6000 x2 上运行双卡 PyTorch demo | 已完成 | `benchmarks/nccl_baseline.csv` |
| 已记录所有硬件和软件版本 | 已完成 | `reports/day03_env_report.md` |
| 已建立实验记录模板 | 已完成 | `docs/experiment_log_template.md` |

## 5. 后续建议

1. 在使用 DDP/FSDP 前，默认带上 `NCCL_P2P_DISABLE=1`，或进一步排查 P2P/CUMEM 超时根因。
2. 创建独立 conda 环境：`ai-train`、`ai-infer`、`ai-kernel`。
3. 安装 vLLM 后重新运行 `python scripts/collect_env.py --out-dir .` 更新报告。
