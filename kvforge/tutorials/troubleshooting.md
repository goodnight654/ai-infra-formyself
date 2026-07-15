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

## T7：本地 vLLM 已启动，但健康检查一直得到 502

### 症状

vLLM 日志显示 `Application startup complete`，但 supervisor 等待超过一分钟；直接
`curl http://127.0.0.1:8200/health` 得到 502。

### 原因

桌面环境设置了 `http_proxy/https_proxy`。Python `urllib` 默认读取这些变量，把
`127.0.0.1` 健康检查错误地发到代理；502 来自代理，不是 vLLM。

### 修复

`wait_for_http()` 使用 `ProxyHandler({})` 显式关闭环境代理。aiohttp benchmark 默认也不
读取环境代理。本地回环地址不应依赖用户是否正确设置 `NO_PROXY`。

### 清理提示

若在 supervisor 修复前强制中断，检查：

```bash
ps -eo pid,ppid,stat,cmd | rg 'vllm serve|VLLM::'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

只终止本轮确定的 vLLM PID，不使用模糊的全局 `pkill`。

## T8：`/reset_prefix_cache` 返回 404

### 症状

两个 vLLM 后端健康、生成正常，但 KVForge 调用显式 reset 时得到：

```text
reset_prefix_cache failed on replica-0: HTTP 404
```

### 原因

vLLM 0.25.1 把 cache reset、sleep 和 RLHF weight-update API 归入开发端点，默认不注册。
它们由环境变量 `VLLM_SERVER_DEV_MODE=1` 开启，而不是普通 CLI 参数。

### 修复与安全边界

M2 配置显式设置 `enable_dev_endpoints: true`，KVForge 只给子进程注入上述环境变量，
且服务绑定 `127.0.0.1`。vLLM 启动日志会显示安全警告。这些端点可以改变缓存和权重，
不要监听公网，也不要通过无认证反向代理暴露。

验证：

```bash
curl --noproxy '*' -X POST http://127.0.0.1:8200/kvforge/cache/reset
```

预期两个后端均返回 200。正式证据保存在 `artifacts/m2_policy_isolation.json`。

## T9：LoRA checkpoint 恢复时报告大量 frozen key 缺失

### 症状

DCP 成功保存，但 resume 在 `set_state_dict()` 报 Qwen base weights 全部 missing。

### 原因

Adapter-only checkpoint 有意不保存 frozen base；PyTorch `StateDictOptions` 默认
`strict=True` 仍要求完整 model state。此外，tied `lm_head/embed_tokens` 曾被
`ignore_frozen_params` 路径保留，使 checkpoint 异常增大到约 279 MiB。

### 修复

KVForge 使用 `ignore_frozen_params=True, strict=False`，再按 `requires_grad` 参数名显式过滤
model state。修复后单卡 LoRA checkpoint 为 6.9 MiB，Single 和 FSDP2 恢复 hash 均匹配。
冻结基座始终从同一个 `model_path` 载入。

证据：`artifacts/m3_checkpoint_strict_failure.json` 和
`benchmarks/processed/m3_training_summary.json`。
