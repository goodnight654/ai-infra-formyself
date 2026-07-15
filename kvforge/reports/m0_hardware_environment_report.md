# M0 硬件与环境基线报告

日期：2026-07-15  
分支：`codex/kvforge-rl-vllm`  
范围：`RL_VLLM.md` 的 M0 硬件、环境、collective 与小模型加载验收

## 1. 验收结论

M0 已完成，但双卡稳定运行依赖明确回退：

```text
NCCL_P2P_DISABLE=1
vLLM TP=2: disable_custom_all_reduce=True
```

在该回退下：

- NVIDIA 官方 nccl-tests 的 all-reduce、all-gather、broadcast 全部 correctness=0 wrong；
- PyTorch/NCCL 三种 collective 连续三轮、12 个尺寸/操作组合全部完成；
- Qwen2.5-0.5B-Instruct 完成真实 vLLM TP=2 加载和生成；
- 未出现随机 OOM，重复基准无通信 hang。

默认 P2P/CUMEM 与 vLLM custom all-reduce 仍分别可复现 all-reduce timeout 和 warmup
timeout，因此这不是“根因已修复”，而是“失败边界已取证且稳定回退已验证”。

## 2. 机器快照

| 项目 | 实测 |
| --- | --- |
| 主机 | `pisces4` |
| CPU | AMD Ryzen Threadripper 7960X，24 cores / 48 threads |
| NUMA | 1 node，CPU 0–47；`numactl` 未安装 |
| 系统内存 | 269,163,900,928 bytes，约 250.68 GiB |
| Swap | 0 |
| GPU | 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| 单卡显存 | 97,887 MiB（约 95.59 GiB） |
| Compute Capability | 12.0 |
| Driver | 580.105.08 |
| GPU power limit | 600 W/卡 |
| 空闲采样温度 | 27–28 °C |

环境版本：

| Python 环境 | Python | torch | torch CUDA | NCCL | vLLM |
| --- | --- | --- | --- | --- | --- |
| `/opt/conda/bin/python` | 3.13.13 | 2.11.0 | 13.0 | 2.28.9 | 未安装 |
| `../.venv-vllm/bin/python` | 3.13.13 | 2.11.0+cu129 | 12.9 | 2.28.9 | 0.25.1+cu129 |

完整原始命令状态见 `artifacts/hardware_manifest.json`，环境快照见
`artifacts/environment.lock`。

## 3. GPU 拓扑

`nvidia-smi topo -m`：

```text
GPU0 <-> GPU1: PHB
CPU Affinity: 0-47
NUMA Affinity: 0
```

PCIe P2P 查询为 `OK`，NVLink P2P 为 `NS`。这两张卡之间没有 NVLink，通信经过 PCIe
Host Bridge。`OK` 只说明驱动报告的 P2P 能力；后续 NCCL 默认路径仍实际超时，所以策略
选择必须以 collective benchmark 为准。

## 4. 默认 P2P 失败与回退

有界诊断命令请求 1 元素 all-reduce。两个 rank 均完成进程组初始化，NCCL 选择：

```text
0 -> 1 via P2P/CUMEM
1 -> 0 via P2P/CUMEM
```

40 秒后两 rank watchdog 均报告：

```text
OpType=ALLREDUCE, NumelIn=1, NumelOut=1
```

证据：`artifacts/nccl_default_p2p_probe.json`。探针状态为 `timeout`，没有生成成功结果。

设置 `NCCL_P2P_DISABLE=1` 后三种 collective 均稳定。因此 M0 与后续本机 DDP/FSDP/TP
默认保留该变量，同时把它记录到每个 artifact，避免把回退结果误称为默认 P2P 性能。

## 5. PyTorch/NCCL 三轮稳定性

配置：world size=2、float32、warmup=10、repeat=50、每轮 1/4/16/64 MiB per-rank
input、`NCCL_P2P_DISABLE=1`。

64 MiB per-rank input 的三轮聚合：

| Collective | slowest-rank latency mean ± stdev | busbw mean ± stdev |
| --- | ---: | ---: |
| all-reduce | 4.321 ± 0.006 ms | 15.532 ± 0.020 GB/s |
| all-gather | 5.106 ± 0.003 ms | 13.144 ± 0.009 GB/s |
| broadcast | 2.546 ± 0.016 ms | 26.356 ± 0.170 GB/s |

12 个操作/尺寸组在三轮中全部有 3 个成功样本，
`artifacts/nccl_stability_summary.json` 的 `all_groups_complete=true`。

all-gather 的 logical message 是两个 rank input 拼接后的输出，因此其 algbw 先使用
`per_rank_input × world_size`，再乘 `(world_size-1)/world_size` 得到 busbw。

## 6. NVIDIA 官方 nccl-tests

上游：`https://github.com/NVIDIA/nccl-tests`  
固定 commit：`a0b82b2260cf5152b9f8c061bbf7eaf0ba096432`  
nccl-tests：2.19.6  
NCCL headers/library：2.28.9

构建使用 CUDA 13.0 和 vLLM wheel 中的 NCCL 2.28.9 headers/library。源码和 binary 位于
ignored `third_party/`，Git 只保存固定 commit、构建脚本和结果。

配置：1–64 MiB、factor=4、2 GPUs、warmup=10、iters=50、validation=1、
`NCCL_P2P_DISABLE=1`。

| Collective | 64 MiB out-of-place busbw | #wrong | 全尺寸平均 busbw |
| --- | ---: | ---: | ---: |
| all-reduce | 15.685 GB/s | 0 | 14.443 GB/s |
| all-gather | 13.133 GB/s | 0 | 12.153 GB/s |
| broadcast | 26.127 GB/s | 0 | 24.337 GB/s |

官方结果与 PyTorch microbenchmark 的平台值一致，支持当前带宽计算。注意 nccl-tests 的
all-gather `size` 是 concatenated output size，而 PyTorch 表格固定的是 per-rank input；
比较 busbw 合理，直接比较两边同名 `size` 会错位。

### 历史公式更正

根目录旧 `scripts/nccl_baseline.py` 将双卡 all-reduce 的总传输估算为
`message × 2 × (world_size-1)`，曾得到约 31.9 GB/s。nccl-tests bus factor 应为
`2 × (world_size-1) / world_size`，world size=2 时旧数值高估 2 倍。KVForge 采用官方
定义；旧 artifact 只保留历史审计价值，不作为 M0 带宽结论。

## 7. 本地模型注册

模型：Qwen2.5-0.5B-Instruct，本地 snapshot
`7ae557604adf67be50417f59c2c2f167def9a775`。

| 字段 | 值 |
| --- | ---: |
| layers | 24 |
| hidden size | 896 |
| Q heads / KV heads | 14 / 2 |
| head dim | 64 |
| attention | GQA |
| context length | 32,768 |
| stored parameters | 494,032,768 |
| BF16 KV bytes/token | 12,288 |
| 理论 60 GiB KV capacity | 5,242,880 tokens |

参数数来自 290 个 safetensors header shape 的精确乘积。理论 KV 值不含 allocator、block
metadata、workspace 或运行时余量。

## 8. vLLM TP=2 smoke

第一次在 `NCCL_P2P_DISABLE=1` 下仍启用 vLLM custom all-reduce，权重与 KV 完成分配，
随后 warmup 卡住，60 秒出现 shared-memory broadcast block 告警，75 秒由探针终止。
证据：`artifacts/vllm_tp2_custom_all_reduce_probe.json`。

关闭 custom all-reduce 后：

| 项目 | 实测 |
| --- | ---: |
| vLLM / torch | 0.25.1 / 2.11.0+cu129 |
| tensor parallel | 2 |
| gpu_memory_utilization | 0.25 |
| 每卡 vLLM 可用 KV memory | 22.34 GiB |
| vLLM GPU KV cache | 3,904,000 tokens |
| load time | 7.055 s |
| generation time | 0.204 s |
| status | ok |

成功证据：`artifacts/vllm_tp2_fallback_probe.json` 与
`artifacts/vllm_model_smoke_tp2.json`。

## 9. M0 交付清单

- `kvforge/hardware/topology.py`
- `kvforge/hardware/nccl_bench.py`
- `kvforge/models/registry.py`
- `scripts/build_nccl_tests.sh`
- `scripts/run_official_nccl_tests.py`
- `scripts/run_nccl_probe.py`
- `scripts/run_vllm_smoke_probe.py`
- `scripts/vllm_model_smoke.py`
- `artifacts/hardware_manifest.json`
- `artifacts/environment.lock`
- `artifacts/model_manifest.json`
- `artifacts/nccl_bandwidth.json`
- `artifacts/nccl_stability_summary.json`
- `artifacts/nccl_tests_*.json`
- `artifacts/vllm_*.json`
- `tutorials/00_project_overview.md`
- `tutorials/01_environment_and_hardware.md`
- `tutorials/02_model_registry_and_kv_math.md`
- `tutorials/troubleshooting.md`

## 10. M1 输入决策

1. 当前 0.5B 模型能轻松单卡驻留，M1 可公平对比 TP=2 与两个独立 DP Replica。
2. PHB + fallback 使高频 TP 通信代价明显，不能从理论 FLOPs 推断 TP 会更快。
3. M1 所有本机 TP 命令默认关闭 custom all-reduce，并把回退写入配置和结果。
4. `gpu_memory_utilization`、max model len 与并发必须由 model registry 先给理论边界，再以
   vLLM profiling 修正。
5. M1 原始请求数据必须保存，避免只留下聚合吞吐而无法解释 TTFT/ITL 尾部。

