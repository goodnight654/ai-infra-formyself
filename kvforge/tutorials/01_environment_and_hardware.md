# 第 1 章：环境、GPU 拓扑与 NCCL 基线

## 1.1 本章目标

完成后你应能：

- 区分 GPU 型号、显存、驱动 CUDA、Toolkit CUDA 和 PyTorch CUDA；
- 看懂 `nvidia-smi topo -m` 的基本拓扑；
- 理解 all-reduce、all-gather、broadcast 分别传什么；
- 生成 M0 的硬件、环境和 NCCL artifacts；
- 遇到 collective hang 时按证据定位，而不是无限等待。

本章不要求你已经理解 Transformer 或强化学习。

## 1.2 驱动、CUDA Toolkit 与框架运行时

初学者常把三个版本混成“CUDA 版本”：

1. `nvidia-smi` 顶部的 CUDA 表示驱动可支持的最高 CUDA API 级别；
2. `nvcc --version` 表示本机 CUDA Toolkit 编译器版本；
3. `python -c 'import torch; print(torch.version.cuda)'` 表示当前 PyTorch wheel 构建时
   使用的 CUDA 版本。

三者不必完全相同。判断 PyTorch 是否可用，应直接运行：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
PY
```

成功标准是 `CUDA available: True` 且 GPU 数符合机器实际情况。版本号看起来“很新”
但 `is_available()` 为 False，仍然是不可用环境。

## 1.3 安装 KVForge 的 M0 包

进入新项目目录：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
python -m pip install -e .
```

`-e` 表示 editable install。你修改 `kvforge/` 下的 Python 源码后不需要重复复制安装。
验证 CLI：

```bash
kvforge --help
kvforge hardware --help
```

若提示 `kvforge: command not found`，先用模块方式验证：

```bash
python -m kvforge.cli.main --help
```

模块方式能运行而命令找不到，通常是 Python 的 scripts 目录没有加入 `PATH`，不是代码
本身失败。

## 1.4 生成硬件与环境清单

当前仓库已有独立 vLLM 虚拟环境，因此同时探测默认 Python 和 vLLM Python：

```bash
kvforge hardware profile \
  --output-dir artifacts \
  --extra-python ../.venv-vllm/bin/python
```

命令生成：

```text
artifacts/hardware_manifest.json
artifacts/environment.lock
```

`hardware_manifest.json` 保存每条探测命令的 stdout、stderr、returncode 和 status。
如果 `numactl` 没安装，文件会记录 `not_found`，而不是假装 NUMA 已检查。

`environment.lock` 保存 Git commit、Python/torch/vLLM/Transformers/TRL 版本和所有探测
命令。它不是 pip lockfile，而是一次实验环境快照；后续还会增加正式依赖锁定。

检查关键字段：

```bash
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("artifacts/hardware_manifest.json").read_text())
print(data["summary"])
print(data["commands"]["gpu_topology"]["stdout"])
for env in data["python_environments"]:
    print(env.get("environment", {}))
PY
```

## 1.5 看懂 GPU 拓扑

直接运行：

```bash
nvidia-smi topo -m
nvidia-smi topo -p2p p
nvidia-smi topo -p2p n
```

`topo -m` 是矩阵。行和列的交点描述两个设备之间的路径。常见缩写包括：

- `X`：同一设备；
- `PIX`：经过至多一个 PCIe bridge；
- `PXB`：经过多个 PCIe bridge；
- `PHB`：经过 PCIe Host Bridge；
- `SYS`：还要跨 NUMA/CPU interconnect；
- `NV#`：通过若干条 NVLink。

路径越长通常意味着更高通信代价，但最终仍要以 collective 实测为准。`topo -p2p p`
和 `topo -p2p n` 分别检查 PCIe P2P 与 NVLink P2P 能力。如果驱动不支持某个查询，
保留错误输出即可。

## 1.6 三种 collective 的直观含义

假设有 GPU 0 和 GPU 1：

### All-Reduce

每张卡各有一份张量，先求和/平均，再把结果发回每张卡。DDP 梯度同步大量使用
all-reduce。

```text
GPU0: A ─┐          ┌─ A+B
         ├─ reduce ─┤
GPU1: B ─┘          └─ A+B
```

### All-Gather

每张卡有一个不同分片，操作结束后每张卡都拿到全部分片。参数或激活从分片恢复完整
视图时经常使用。

```text
GPU0: A ─┐          ┌─ [A, B]
         ├─ gather ─┤
GPU1: B ─┘          └─ [A, B]
```

### Broadcast

由一个 source rank 把同一份数据发给其他 rank。初始化或传播控制数据时常见。

```text
GPU0: A ──────────────> GPU1: A
```

## 1.7 运行双卡 NCCL 基线

当前主机历史上默认 P2P/CUMEM 路径会在第一次 all-reduce 超时。因此稳定基线先使用：

```bash
NCCL_P2P_DISABLE=1 python -m torch.distributed.run \
  --standalone \
  --nproc-per-node=2 \
  -m kvforge.hardware.nccl_bench \
  --output artifacts/nccl_bandwidth.json \
  --collectives all_reduce all_gather broadcast \
  --numel 262144 1048576 4194304 16777216 \
  --warmup 10 \
  --repeat 50 \
  --timeout-sec 120
```

参数解释：

- `--nproc-per-node=2`：启动两个进程，每个进程绑定一张 GPU；
- `--numel`：每个 rank 的张量元素数；float32 每个元素 4 字节；
- `--warmup 10`：正式计时前运行 10 次，避开首次初始化成本；
- `--repeat 50`：正式循环 50 次后取单次平均；
- `--timeout-sec 120`：进程组 collective 超过 120 秒时失败，不无限挂住。

结果中的 `avg_ms_slowest_rank` 取两张卡中较慢 rank 的时间，因为 collective 只有最慢
参与者完成后才真正完成。`bus_bandwidth_gbps` 使用 nccl-tests 风格的 collective 因子，
便于不同 collective 观察，但公开比较时仍要注明本项目是 PyTorch microbenchmark，
不是直接运行官方 `nccl-tests` 二进制。

## 1.8 如何判断结果可信

打开结果：

```bash
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("artifacts/nccl_bandwidth.json").read_text())
print("backend:", data["backend"])
print("NCCL:", data["nccl_version"])
print("P2P disabled:", data["environment"]["NCCL_P2P_DISABLE"])
for row in data["results"]:
    print(
        row["collective"],
        row["payload_bytes_per_rank"],
        f'{row["avg_ms_slowest_rank"]:.4f} ms',
        f'{row["bus_bandwidth_gbps"]:.2f} GB/s',
    )
PY
```

可信的最低条件：

- 三种 collective、所有尺寸都有 `status: ok`；
- 环境字段明确记录是否禁用 P2P；
- 两张设备名称与显存正确；
- 大消息带宽不会每次随机掉到接近 0；
- 连续重复运行不会随机 hang。

不要把单轮最大带宽称为硬件极限。正式报告需要多轮运行并给出均值与离散程度。

## 1.9 collective hang 的定位顺序

当终端长时间没有输出：

1. 不要让它无限等待，保留 `--timeout-sec` 或外层 `timeout`；
2. 检查两个 rank 是否都完成 `init_process_group`；
3. 设置 `NCCL_DEBUG=INFO` 和 `TORCH_DISTRIBUTED_DEBUG=DETAIL`；
4. 从日志定位卡在 init、barrier 还是具体 collective；
5. 检查 `nvidia-smi topo -m` 和 P2P 查询；
6. 当前机器可尝试 `NCCL_P2P_DISABLE=1`，但要把回退写入 artifact；
7. 只有稳定复现后，才继续更大模型或高频 TP 通信。

诊断命令示例：

```bash
NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL \
python -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  -m kvforge.hardware.nccl_bench \
  --output artifacts/nccl_diagnostic.json \
  --collectives all_reduce \
  --numel 1 \
  --warmup 0 --repeat 1 --timeout-sec 30
```

若默认路径失败，再用相同参数加 `NCCL_P2P_DISABLE=1`。两次结果共同构成故障证据。

## 1.10 运行单元测试

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q
```

M0 单元测试不要求 GPU；它检查失败命令是否被保留、artifact 是否写出、KV 公式和
collective 带宽因子。真正的双卡正确性由上面的 NCCL 运行证据负责。

## 1.11 实验记录模板

每次 NCCL 重测至少记录：

```text
日期和时间：
Git commit：
命令：
GPU topology：
NCCL_P2P_DISABLE：
collectives：
numel：
warmup/repeat：
是否全部成功：
最大大消息 bus bandwidth：
是否出现 hang/timeout：
artifact 路径：
```

## 1.12 本章验收

- [ ] `hardware_manifest.json` 和 `environment.lock` 已生成；
- [ ] 能解释三个 CUDA 版本来源；
- [ ] 能从拓扑矩阵说出两张卡的大致通信路径；
- [ ] 三种 NCCL collective 均有结果；
- [ ] 知道当前结果是否依赖 `NCCL_P2P_DISABLE=1`；
- [ ] 测试通过；
- [ ] 能指出单元测试证据与真实双卡性能证据的区别。

