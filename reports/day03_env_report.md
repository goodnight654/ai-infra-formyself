# Day 03 Environment Report

## 系统与工具版本

| 项目 | 实际结果 |
| --- | --- |
| collected_at | 2026-07-09T00:09:11 |
| hostname | pisces4 |
| OS | Rocky Linux 9.7 (Blue Onyx) |
| kernel | 5.14.0-570.17.1.el9_6.x86_64 |
| Python | 3.13.13 |
| CONDA_DEFAULT_ENV | base |
| Driver CUDA | 13.0 |
| nvcc CUDA | 13.0 |
| nvidia-smi path | /usr/bin/nvidia-smi |
| nvcc path | /usr/local/cuda/bin/nvcc |
| nccl command | not found |

## PyTorch / NCCL / vLLM

| 项目 | 实际结果 |
| --- | --- |
| PyTorch | 2.11.0+cu130 |
| torch.cuda.is_available | True |
| torch CUDA | 13.0 |
| NCCL | 2.28.9 |
| NCCL source | PyTorch bundled/runtime |
| vLLM | not installed |

说明：NCCL 通常没有 `nccl --version` 这个通用命令；这里的 NCCL 版本来自 `torch.cuda.nccl.version()`。


## PyTorch CUDA Devices

| index | name | memory_gib | compute_capability |
| --- | --- | --- | --- |
| 0 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 94.97 | 12.0 |
| 1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 94.97 | 12.0 |

## 原始命令状态

| 命令 | status | returncode |
| --- | --- | --- |
| nvidia-smi query | ok | 0 |
| nvidia-smi | ok | 0 |
| nvcc --version | ok | 0 |
