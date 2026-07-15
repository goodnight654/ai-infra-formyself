# KVForge 故障排查手册

本手册只记录真实发生过、能够复现或有 artifact 的故障。每条故障都区分症状、失败点、
证据、回退与尚未解决的根因。

## T1：终端出现 Flatpak/OpenSSL 噪声

### 症状

许多无关命令前出现：

```text
flatpak: ... ADS2026/.../libcrypto.so.3: version `OPENSSL_3.4.0' not found
```

### 判断

这是 ADS 的 `LD_LIBRARY_PATH` 污染系统工具产生的 shell 启动噪声。若目标命令 exit code
为 0 且真实输出正确，它不代表 KVForge 测试失败。

### 回退

对可能加载系统 OpenSSL/CUDA 动态库的命令使用：

```bash
env -u LD_LIBRARY_PATH <command>
```

但 NCCL tests 运行时需要自己的 NCCL library path，此时应设置为最小明确值，而不是继承
ADS 路径。

## T2：默认 NCCL P2P/CUMEM 在首个 all-reduce 超时

### 症状

两 rank 成功初始化，但 1 元素 all-reduce 在 40 秒 watchdog timeout：

```text
OpType=ALLREDUCE, NumelIn=1, NumelOut=1
via P2P/CUMEM
```

### 证据

`artifacts/nccl_default_p2p_probe.json`。探针有外层超时并清理整个进程组，不会留下占用
GPU 的孤儿进程。

### 已验证回退

```bash
NCCL_P2P_DISABLE=1 ...
```

回退后三种 collective 连续三轮完成；它走的路径不是默认 P2P，因此报告和 benchmark
必须保留这个环境变量。

### 边界

`nvidia-smi topo -p2p p` 返回 `OK`，但这并不保证当前 PyTorch/NCCL P2P/CUMEM 路径
稳定。驱动能力查询与端到端 collective 实测是两类证据。

## T3：vLLM TP=2 custom all-reduce 卡在 warmup

### 症状

模型权重和 KV Cache 已分配，但引擎 60 秒没有拿到共享内存广播块：

```text
No available shared memory broadcast block found in 60 seconds
```

### 证据

`artifacts/vllm_tp2_custom_all_reduce_probe.json`。该运行同时设置了
`NCCL_P2P_DISABLE=1`，但启用了 vLLM custom all-reduce，最终 75 秒超时。

### 已验证回退

TP>1 时同时使用：

```text
NCCL_P2P_DISABLE=1
disable_custom_all_reduce=True
```

证据为 `artifacts/vllm_tp2_fallback_probe.json` 和
`artifacts/vllm_model_smoke_tp2.json`。

## T4：探针把 venv Python 解析成基础解释器

### 症状

```text
ModuleNotFoundError: No module named 'vllm'
```

但 `../.venv-vllm/bin/python` 中实际安装了 vLLM。

### 原因

对 venv symlink 使用 `Path.resolve()` 得到 `/opt/conda/bin/python`，破坏了虚拟环境入口
语义。

### 修复

只把路径转成 absolute，不解析 symlink。硬件 profiler 也采用相同规则，因此基础 Python
和 vLLM Python 会记录成两个环境。

## T5：nccl-tests JSON 没有覆盖旧文件

### 症状

重新运行返回 0，但 JSON 的 `start_time` 仍是上一次时间，里面还保留完整桌面环境变量。

### 原因

官方工具避免直接覆盖已存在的 `-J` 输出。

### 修复

KVForge wrapper 只删除即将生成的三个已知结果文件，再用最小环境启动。最终 JSON 的
`env` 仅包含 PATH、HOME、LANG、LD_LIBRARY_PATH、CUDA_VISIBLE_DEVICES、
NCCL_P2P_DISABLE 和 NCCL_DEBUG，不提交代理、桌面会话或其他无关状态。

## T6：历史 NCCL bus bandwidth 被高估两倍

### 症状

旧根目录 benchmark 对 64 MiB 双卡 all-reduce 报告约 31.9 GB/s，而官方 nccl-tests
和 KVForge 都约 15.6 GB/s。

### 原因

旧公式使用：

```text
message_bytes × 2 × (world_size - 1) / time
```

但 nccl-tests 的 all-reduce bus factor 是：

```text
2 × (world_size - 1) / world_size
```

world size=2 时旧公式多了一倍。KVForge 已用官方 `busbw` 对齐并为 all-gather 区分
per-rank input 与 concatenated output。旧 artifact 保留为历史记录，但不再作为当前
链路带宽结论。

