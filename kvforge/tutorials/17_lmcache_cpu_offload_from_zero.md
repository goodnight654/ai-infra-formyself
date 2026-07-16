# 从零理解并复现 LMCache CPU KV Offload

本章对应 `RL_VLLM.md` 的 E10 和实施矩阵 G11。它面向第一次接触 LLM Serving、KV Cache、
vLLM 和 LMCache 的读者。读完并完成练习后，你应该能够：

1. 解释自回归生成为什么需要 KV Cache；
2. 区分普通 KV Cache、Prefix Cache 和 CPU Offload；
3. 手算一个模型每 token 的 KV 字节数；
4. 解释“第二次请求命中”为什么不一定证明 CPU Offload 有用；
5. 启动 Prefix-only 和 LMCache CPU 两种服务；
6. 构造超过 GPU KV 容量、但仍能放入 CPU cache 的工作集；
7. 从 API usage、Prometheus counter 和 engine log 三种口径验证命中；
8. 读懂 store/retrieve token、容量、成本和带宽；
9. 分析 TTFT、E2E、整段 workload 墙钟、冷启动和 RSS 的取舍；
10. 运行 2 个 variant × 3 次独立冷启动的正式矩阵；
11. 识别 hash seed、进程树采样、缓存未逐出和 CPU 池不足等常见错误；
12. 清楚说明本实验能证明什么、不能证明什么。

本章不要求你学过深度学习。你只需要会打开终端、复制命令、查看文本文件。所有命令默认从：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

开始执行。

---

## 1. 先理解语言模型怎么生成 token

语言模型不是一次写出完整句子。它重复执行：

```text
输入已有 token -> 预测下一个 token -> 把新 token 接回输入 -> 再预测
```

假设 prompt 有 4 个 token：

```text
[A, B, C, D]
```

模型先计算 `P(next | A,B,C,D)`，选出 `E`；下一步再计算：

```text
P(next | A,B,C,D,E)
```

如果每一步都从头计算 A 到 E，前面的工作会被重复很多次。Transformer attention 中，历史
token 的 Key 和 Value 可以保存下来；新一步只需计算新 token，并读取历史 K/V。这就是 KV
Cache 的基本价值。

### 1.1 K、V 是什么

Transformer attention 会从 hidden state 生成 Query、Key 和 Value：

```text
Q = X Wq
K = X Wk
V = X Wv
Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V
```

你不需要先推导完整公式，只要记住：

- 当前 token 的 Query 用来“询问”历史；
- 历史 token 的 Key 用来参与匹配；
- 历史 token 的 Value 提供被聚合的信息；
- 生成下一 token 时，历史 K/V 不变，因此可以缓存。

### 1.2 KV Cache 为什么会很大

每个历史 token、每个 Transformer layer 都有 K 和 V。模型越深、KV head 越多、上下文越长，
缓存越大。长 prompt 与高并发会很快用尽 GPU 显存，即使模型权重本身不大。

---

## 2. 三个容易混淆的概念

### 2.1 普通生成 KV Cache

一个请求正在生成时，它要保存自己已经处理过的 token KV。请求结束后，这份缓存可能被释放。
它解决的是同一个请求内部的重复计算。

### 2.2 Prefix Cache

如果两个请求有相同开头，第二个请求可以复用第一个请求已经计算的 prefix KV：

```text
请求 1: [共同 system prompt][用户问题 A]
请求 2: [共同 system prompt][用户问题 B]
```

vLLM 会把 prefix 分块、哈希，并在 GPU KV block 中查找相同块。这解决的是不同请求之间的
共同前缀复用。

### 2.3 KV Offload

GPU KV 空间有限。Offload 把可复用 KV 复制到更大、但更慢的存储层，例如：

```text
最快、最小：GPU HBM
       ↓ 被逐出或主动保存
较慢、较大：CPU RAM
       ↓ 可选
更慢、更大：本地磁盘 / 远端对象存储 / 分布式缓存
```

G11 只验证第一层扩展：GPU → 本机 CPU RAM。它不使用磁盘、远端存储或跨机器共享。

---

## 3. 用一个生活类比理解缓存层级

可以把 GPU KV 看成桌面，CPU RAM 看成身旁的文件柜：

- 正在使用的资料放桌面，拿取最快；
- 桌面满了，要把旧资料移走；
- 没有文件柜时，旧资料被丢弃，之后只能重新计算；
- 有文件柜时，可以先归档，需要时再拿回桌面；
- 归档和取回都需要时间，也占用文件柜空间。

这个类比有两个重要结论：

1. 文件柜不会让第一次阅读更快；第一次还多了一次归档成本；
2. 只有资料从桌面被移走后再次需要，文件柜的容量价值才真正出现。

因此“同一个 prompt 连续请求两次”不是强 CPU offload 证据。第二次请求时资料可能仍在 GPU
桌面，根本没有从 CPU 文件柜取回。

---

## 4. 从零手算 Qwen2.5-0.5B 的 KV 大小

一般 dense/GQA 模型每 token 的 KV 字节数可写成：

```text
bytes_per_token =
    2                 # K 和 V 两份
  × num_layers
  × num_kv_heads
  × head_dim
  × dtype_bytes
```

本实验模型参数：

```text
num_layers   = 24
num_kv_heads = 2
head_dim     = 64
BF16 bytes   = 2
```

代入：

```text
2 × 24 × 2 × 64 × 2 = 12,288 bytes/token
```

也就是每个 token 需要 12 KiB KV。

### 4.1 单个 7,168-token 前缀

```text
7,168 × 12,288 = 88,080,384 bytes
88,080,384 / 1024^3 ≈ 0.0820 GiB
```

正式 LMCache log 每个前缀也报告 `size: 0.0820 GB`。这里日志标签写 GB，但数值更接近 GiB
口径；报告保留原日志字段，不擅自改写标签。

### 4.2 GPU 能放多少

vLLM 正式启动日志：

```text
GPU KV cache size: 128,192 tokens
```

换算：

```text
128,192 × 12,288 / 1024^3 ≈ 1.467 GiB
```

### 4.3 正式工作集有多大

回访前共写入 21 个互异前缀：

```text
21 × 7,168 = 150,528 token
150,528 × 12,288 / 1024^3 ≈ 1.7227 GiB
```

比较：

```text
GPU 容量：128,192 token
工作集：  150,528 token
超出：     22,336 token，约 17.42%
```

LMCache CPU 池设为 2.0 GiB，所以实验刻意选择：

```text
GPU 放不下 < 工作集 < CPU pool 放得下
```

这就是容量实验的核心。

---

## 5. Chunk、Block、Hash 与 LRU

### 5.1 为什么缓存要分块

若把整个 prompt 当成一个 key，只有完全相同的 prompt 才能命中。分块后，较长 prompt 的前几
块相同也能复用。

本轮 LMCache：

```yaml
chunk_size: 256
```

7,168 恰好是：

```text
7,168 / 256 = 28 chunks
```

没有不完整尾块，避免 `save_unfull_chunk` 语义干扰。

### 5.2 Hash 用来做什么

缓存不能把几千 token 直接当长字符串逐个比较。它通常为 token chunk 计算 hash：

```text
hash(chunk tokens + model/cache namespace) -> cache key
```

同样 token 和同样 namespace 应得到相同 key。若不同进程的 Python builtin hash seed 不同，
可能发生“明明相同却查不到”。KVForge 在 LMCache 子进程环境中固定：

```text
PYTHONHASHSEED=0
```

### 5.3 LRU 是什么

LRU 是 Least Recently Used，优先逐出最久没访问的内容。正式顺序为：

```text
P0, P1, P2, ... P20, 再访问 P0
```

P0 最早写入，中途没有访问，因此在 GPU 空间不足时应成为最早被逐出的前缀之一。

### 5.4 为什么 filler 必须互异

如果 P1–P20 都使用相同 token，它们会互相命中，不会增加 20 份独立工作集。G11 使用：

```text
P0: [1000, 1000, ..., 1000]
P1: [1001, 1001, ..., 1001]
P2: [1002, 1002, ..., 1002]
...
P20:[1020, 1020, ..., 1020]
```

token ID 均在模型词表内，不同前缀从第一个 block 就不同，因此能够真实消耗独立 KV 容量。

---

## 6. G11 的完整请求时间线

每轮有 22 个请求：

```text
request 01: store-target，P0
request 02: filler-01，P1
...
request 21: filler-20，P20
request 22: revisit-target，再请求 P0
```

两个 variant 使用完全相同的 token、顺序、输出长度和采样参数。

### 6.1 Prefix-only 的预期

```text
P0 首次：计算并进入 GPU prefix cache
P1...P20：不断占用 GPU block，P0 被逐出
P0 回访：GPU 中找不到，重新 prefill
```

验收：

```text
cached_prompt_tokens = 0
external_prefix_hits = 0
LMCache store/retrieve operation = 0
```

### 6.2 LMCache CPU 的预期

```text
P0 首次：计算，并复制到 CPU
P1...P20：各自复制到 CPU；GPU 中 P0 被逐出
P0 回访：GPU 找不到，LMCache 在 CPU 找到并取回
```

验收：

```text
cached_prompt_tokens >= 90% × 7,168
external_prefix_hits >= 90% × 7,168
store token >= 150,528
retrieve token >= 90% × 7,168
store/retrieve bandwidth > 0
```

正式值远高于 90% 门槛：API/Prometheus 为 7,167/7,168，transport log 为完整 7,168。

---

## 7. 项目中的配置流向

配置从 YAML 到 vLLM 子进程经过：

```text
configs/serve/*.yaml
        ↓ load_runtime_config
RuntimeConfig / ServeConfig
        ↓ validate_runtime_config
字段与文件存在性检查
        ↓ build_engine_spec
vLLM command + child environment
        ↓ ManagedProcess
真实 vLLM / EngineCore
```

### 7.1 Prefix-only 配置

文件：`configs/serve/qwen_g11_prefix_only.yaml`

关键部分：

```yaml
serve:
  parallel_mode: single
  host: 127.0.0.1
  port: 8274
  cuda_devices: [1]
  gpu_memory_utilization: 0.03
  enable_prefix_caching: true
  enable_chunked_prefill: true
  enforce_eager: true
  max_num_batched_tokens: 8192
```

这两个 YAML 没有重复写出全局默认值；`ServeConfig` 的有效默认还包括：

```yaml
enable_prompt_tokens_details: true
enable_kv_cache_metrics: true
kv_cache_metrics_sample: 1.0
```

`enable_prompt_tokens_details` 使 Completion API usage 返回 cached token 数；
`enable_kv_cache_metrics` 使 vLLM 暴露 native/external prefix counter。正式 artifact 的 resolved
config 和 engine command 都保存了最终有效值，不能只看 YAML 是否显式出现字段。

### 7.2 LMCache Serving 配置

文件：`configs/serve/qwen_g11_lmcache_cpu.yaml`

在相同 baseline 上增加：

```yaml
lmcache_config_file: ../lmcache/g11_cpu_offload.yaml
kv_transfer_config:
  kv_connector: LMCacheConnectorV1Dynamic
  kv_role: kv_both
  kv_connector_module_path: lmcache.integration.vllm.lmcache_connector_v1
```

字段含义：

- `kv_connector`：要加载的 connector 类；
- `kv_role: kv_both`：同一 engine 既保存 KV，也读取 KV；
- `kv_connector_module_path`：从安装的 LMCache 包加载实现，而不是假定 vLLM 内置版本；
- `lmcache_config_file`：CPU backend 的具体容量与行为。

### 7.3 LMCache CPU 配置

文件：`configs/lmcache/g11_cpu_offload.yaml`

```yaml
chunk_size: 256
local_cpu: true
max_local_cpu_size: 2.0
save_unfull_chunk: false
enable_async_loading: false
enable_blending: false
use_layerwise: false
```

为什么暂时关闭三个优化：

- `enable_async_loading=false`：不把异步调度加入 E10 变量；
- `enable_blending=false`：不测试非连续片段复用；
- `use_layerwise=false`：不比较逐层传输流水线。

G11 的问题只有一个：增加 CPU cache 层后，超过 GPU 容量的 prefix 是否能被取回，以及代价
是多少。

---

## 8. 安装与环境检查

当前仓库的正式环境已经安装 LMCache。以下步骤用于理解或在新机器复现。

### 8.1 不要先修改系统 Python

本项目 vLLM 环境位于：

```text
/home/wenlong/llmads/infra-formyself/.venv-vllm
```

先确认解释器：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -c \
  'import sys; print(sys.executable); print(sys.version)'
```

`env -u LD_LIBRARY_PATH` 用于去掉 ADS 注入的动态库路径；本机若不清理，系统工具可能错误加载
ADS 自带 OpenSSL/CUDA 依赖。

### 8.2 安装前先锁定环境

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip freeze --all \
  > /tmp/lmcache-pip-before.txt

env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip install --dry-run \
  'lmcache==0.5.1'
```

阅读 dry-run，特别关注 NumPy、protobuf、OpenTelemetry 和 Prometheus 依赖是否会改变。确认后：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip install \
  'lmcache==0.5.1'

env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip check

env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pip freeze --all \
  > /tmp/lmcache-pip-after.txt
```

本轮真实安装使若干间接依赖降级；完整前后快照已经进入
`artifacts/g11_environment_lock.json`。不要只检查 `import lmcache`，还要运行 `pip check` 和
真实服务 smoke。

### 8.3 验证核心导入

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import importlib.metadata
import lmcache.c_ops
import torch
import vllm
from lmcache.integration.vllm.lmcache_connector_v1 import (
    LMCacheConnectorV1Dynamic,
)

for package in ("lmcache", "vllm", "torch", "numpy", "psutil"):
    print(package, importlib.metadata.version(package))
print("cuda", torch.version.cuda)
print("connector", LMCacheConnectorV1Dynamic)
print("c_ops", lmcache.c_ops)
PY
```

正式环境应包含：

```text
lmcache 0.5.1
vllm 0.25.1+cu129
torch 2.11.0+cu129
numpy 2.2.6
psutil 7.2.2
cuda 12.9
```

版本变化后不要机械要求完全相同；应重新跑测试和正式矩阵，并把新版本写入新 artifact。

---

## 9. 先运行配置和单元测试

运行 G11 相关测试：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_lmcache_offload.py \
  tests/unit/test_g11_runner.py \
  tests/unit/test_runtime_config.py \
  tests/unit/test_vllm_engine.py
```

这些测试分别覆盖：

- native/external Prometheus counter 解析；
- LMCache store/retrieve log 解析；
- GPU KV capacity log 解析；
- 互异 eviction prompt 构造；
- 新 session 子进程仍被递归 RSS sampler 捕获；
- connector、role、config file 校验；
- `--kv-transfer-config` 转发；
- `LMCACHE_CONFIG_FILE` 与 `PYTHONHASHSEED=0` 注入。

单元测试不能替代真实 GPU offload，但它能提前拦截明显的配置与聚合错误。

---

## 10. 手动启动 Prefix-only 服务

打开终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_g11_prefix_only.yaml
```

服务前台运行，不要关闭终端。打开终端 B：

```bash
curl --noproxy '*' -s http://127.0.0.1:8274/health
```

如果返回健康响应，再查看模型：

```bash
curl --noproxy '*' -s http://127.0.0.1:8274/v1/models | \
  ../.venv-vllm/bin/python -m json.tool
```

停止服务时回到终端 A，按 `Ctrl-C`。不要用 `kill -9` 作为常规停止方式；正常 SIGINT/SIGTERM
会让 vLLM 和 EngineCore 释放 CUDA/共享资源。

---

## 11. 手动运行一个弱命中 smoke

这个 smoke 只检查服务和 usage 字段，不证明 CPU 容量扩展。

保持服务运行，在终端 B 执行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import json
import urllib.request

url = "http://127.0.0.1:8274/v1/completions"
payload = {
    "model": "kvforge-qwen-g11",
    "prompt": [1000] * 4096,
    "max_tokens": 8,
    "min_tokens": 8,
    "temperature": 0,
    "ignore_eos": True,
    "stream": False,
}

for index in range(2):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    print(index + 1, json.dumps(result["usage"], ensure_ascii=False))
PY
```

第二次通常会出现大量 `cached_tokens`。但此刻 prompt 很可能仍在 GPU，所以结论只能是：

```text
Prefix Cache 基本工作
```

不能写成：

```text
LMCache CPU Offload 已证明
```

---

## 12. 手动启动 LMCache 服务配置

先停止 Prefix-only，再在终端 A 执行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m kvforge.cli.main serve \
  --config configs/serve/qwen_g11_lmcache_cpu.yaml
```

健康后检查 engine log：

```bash
rg -n \
  'GPU KV cache size|LMCacheConnector|LocalCPUBackend|PYTHONHASHSEED|LMCache initialized' \
  benchmarks/raw/g11/server_logs/qwen-g11-lmcache-cpu-single.log
```

至少应看到：

```text
GPU KV cache size: ... tokens
Creating v1 connector with name: LMCacheConnectorV1Dynamic
Created backend: LocalCPUBackend
LMCache initialized ... version 0.5.1 ... vllm version 0.25.1
```

不应看到：

```text
Using builtin hash without PYTHONHASHSEED set
```

`Could not load 'builtin' from vLLM. Using builtin hash` 可能仍出现；真正需要消除的是后续
“seed 未设置”警告。正式配置通过固定 seed 保证跨进程 hash 稳定。

---

## 13. 手动运行完整逐出 workload

保持 LMCache 服务运行，在终端 B 执行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import asyncio
import json
from pathlib import Path

from kvforge.benchmark.lmcache_offload import run_eviction_workload
from kvforge.runtime.config import load_runtime_config

config = load_runtime_config(Path("configs/serve/qwen_g11_lmcache_cpu.yaml"))
result = asyncio.run(
    run_eviction_workload(
        config,
        prompt_len=7168,
        filler_count=20,
        output_len=8,
    )
)
print(json.dumps({
    "methodology": result["methodology"],
    "revisit": result["revisit"],
    "revisit_metrics": result["metrics"]["revisit_delta"],
}, indent=2))
PY
```

当前正式环境的典型结果：

```json
{
  "revisit": {
    "cached_prompt_tokens": 7167,
    "prompt_tokens": 7168
  },
  "revisit_metrics": {
    "prefix_hits": 0,
    "external_prefix_queries": 7168,
    "external_prefix_hits": 7167
  }
}
```

这里 `prefix_hits=0` 很重要：不是 native GPU prefix 命中；命中来自 external cache。

### 13.1 检查 CPU 传输日志

```bash
rg -n 'Stored 7168|Retrieved 7168' \
  benchmarks/raw/g11/server_logs/qwen-g11-lmcache-cpu-single.log
```

预期 21 行 store 和 1 行 retrieve。计数：

```bash
rg -c 'Stored 7168' \
  benchmarks/raw/g11/server_logs/qwen-g11-lmcache-cpu-single.log
rg -c 'Retrieved 7168' \
  benchmarks/raw/g11/server_logs/qwen-g11-lmcache-cpu-single.log
```

应分别接近：

```text
21
1
```

### 13.2 再做 Prefix-only 对照

停止 LMCache，启动 Prefix-only，用相同 `run_eviction_workload`，只把 config 路径改成：

```text
configs/serve/qwen_g11_prefix_only.yaml
```

预期回访 `cached_prompt_tokens=0`。若不是 0，说明工作集没有真正逐出目标，不能开始正式矩阵；
应增加 filler，或降低受控 GPU KV 容量，但两个 variant 必须同步修改。

---

## 14. 三种证据为什么都要保留

### 14.1 API usage

请求返回：

```json
"prompt_tokens_details": {
  "cached_tokens": 7167
}
```

它回答“这个请求有多少 prompt token 被缓存复用”，最贴近客户端体验。

### 14.2 Prometheus counter

正式 workload 在回访前后抓 `/metrics`，计算差值：

```text
vllm:prefix_cache_queries_total
vllm:prefix_cache_hits_total
vllm:external_prefix_cache_queries_total
vllm:external_prefix_cache_hits_total
```

它区分 native GPU 和 external cache，避免把任意 cached token 都归因于 LMCache。

### 14.3 LMCache engine log

日志给出：

```text
Stored N tokens, size, cost, throughput
Retrieved N tokens, size, cost, throughput
```

它证明真实 CPU transfer，而不仅是调度器报告逻辑命中。

### 14.4 三者不必数值完全相同

正式回访：

```text
API cached              = 7167
external Prometheus hit = 7167
LMCache logical hit     = 7168
LMCache retrieved       = 7168
```

最后一个 token 位于 prefill/decode 边界，调度器计入可复用 prompt 的方式与 chunk transport 的
方式不同。正确做法是分别保存并解释口径，而不是强行把所有数字改成一致。

---

## 15. 正式矩阵怎么运行

### 15.1 为什么要求 Git 工作区干净

正式结果记录 `implementation_commit`。若运行时还有未提交代码，artifact 只记录 HEAD，无法
知道结果究竟对应哪些改动。runner 因此在启动 GPU 前检查：

```bash
git status --short
```

必须为空。

### 15.2 默认命令

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g11_lmcache_matrix.py
```

默认执行：

```text
prefix_only repeat 1
prefix_only repeat 2
prefix_only repeat 3
lmcache_cpu repeat 1
lmcache_cpu repeat 2
lmcache_cpu repeat 3
```

每轮都启动新 vLLM，运行 22 个顺序请求，停止服务并保存日志。

### 15.3 已有输出时不要覆盖

正式 runner 会拒绝已有路径。复现实验请用全新名字：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g11_lmcache_matrix.py \
  --raw-root benchmarks/raw/g11/reproduction-01 \
  --output artifacts/g11_reproduction_01.json \
  --processed-output benchmarks/processed/g11_reproduction_01.json \
  --environment-output artifacts/g11_reproduction_01_environment.json
```

不要删除正式 artifact 只为让默认命令通过。

### 15.4 主要参数

```text
--repeats 3
--prompt-len 7168
--filler-count 20
--output-len 8
--min-revisit-fraction 0.90
--server-timeout-sec 240
```

改变 prompt/filler 后，必须重新确认：

```text
working_set_tokens > parsed_gpu_kv_capacity_tokens
```

否则 runner 会拒绝容量结论。

---

## 16. 正式 artifact 逐层阅读

主文件：

```text
artifacts/g11_lmcache_cpu_offload_matrix.json
```

### 16.1 顶层完整性

```bash
jq '{
  pass,
  implementation_commit,
  experiment,
  validation_failures,
  record_count: (.records | length)
}' artifacts/g11_lmcache_cpu_offload_matrix.json
```

正式结果：

```text
pass = true
validation_failures = []
record_count = 6
```

### 16.2 方法学

```bash
jq '.methodology' artifacts/g11_lmcache_cpu_offload_matrix.json
```

重点检查：

- 2 个 variant；
- 每 variant 3 次；
- 7,168-token prefix；
- 20 fillers；
- 150,528-token 工作集；
- fresh server per repeat；
- concurrency 1；
- deterministic sampling。

### 16.3 每轮容量门

```bash
jq -r '
  .records[] |
  [.variant, .repeat, .gpu_kv_capacity_tokens,
   .workload.methodology.working_set_tokens, .pass] | @tsv
' artifacts/g11_lmcache_cpu_offload_matrix.json
```

每行都应满足：

```text
150528 > 128192
pass = true
```

### 16.4 每轮回访命中

```bash
jq -r '
  .records[] |
  [.variant, .repeat,
   .workload.revisit.cached_prompt_tokens,
   .workload.metrics.revisit_delta.prefix_hits,
   .workload.metrics.revisit_delta.external_prefix_hits] | @tsv
' artifacts/g11_lmcache_cpu_offload_matrix.json
```

正式值：

```text
prefix_only  1..3  cached=0     native=0  external=0
lmcache_cpu  1..3  cached=7167  native=0  external=7167
```

### 16.5 每轮传输

```bash
jq -r '
  .records[] | select(.variant == "lmcache_cpu") |
  [.repeat,
   .lmcache_transfer_summary.store.transferred_tokens,
   .lmcache_transfer_summary.store.size_gb,
   .lmcache_transfer_summary.store.effective_throughput_gbps,
   .lmcache_transfer_summary.retrieve.transferred_tokens,
   .lmcache_transfer_summary.retrieve.effective_throughput_gbps] | @tsv
' artifacts/g11_lmcache_cpu_offload_matrix.json
```

### 16.6 聚合性能

```bash
jq '{variants, comparison}' \
  artifacts/g11_lmcache_cpu_offload_matrix.json
```

正式均值：

```text
Prefix-only revisit TTFT = 36.69 ms
LMCache revisit TTFT      = 23.33 ms
TTFT speedup              = 1.573×

Prefix-only revisit E2E   = 70.28 ms
LMCache revisit E2E       = 57.93 ms
E2E speedup               = 1.213×
```

---

## 17. 如何读 raw 证据

目录结构：

```text
benchmarks/raw/g11/formal/
├── prefix_only/
│   ├── repeat-01/
│   ├── repeat-02/
│   └── repeat-03/
└── lmcache_cpu/
    ├── repeat-01/
    ├── repeat-02/
    └── repeat-03/
```

每个 repeat：

```text
engine.log       vLLM / LMCache 完整服务日志
requests.jsonl   22 条 phase-tagged 请求
process-rss.jsonl 递归进程树 RSS 时序
record.json      本轮配置、结果、解析值和 gate
supervisor.log   外层 supervisor 标准输出
```

### 17.1 检查请求数量和状态

```bash
wc -l benchmarks/raw/g11/formal/*/*/requests.jsonl
```

每个文件应为 22 行。

```bash
jq -r '[.phase, .record.status, .record.cached_prompt_tokens] | @tsv' \
  benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/requests.jsonl | tail
```

最后一行 `revisit-target` 应为 `ok` 和 7167。

### 17.2 检查 connector 与 backend

```bash
rg -n 'LMCacheConnectorV1Dynamic|Created backend: LocalCPUBackend' \
  benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/engine.log
```

Prefix-only log 不应出现这些标志：

```bash
if rg -n 'LMCacheConnector|LocalCPUBackend' \
  benchmarks/raw/g11/formal/prefix_only/repeat-01/engine.log; then
  echo 'ERROR: baseline unexpectedly loaded LMCache'
  exit 1
fi
```

### 17.3 检查 hash seed 警告

```bash
if rg -n 'Using builtin hash without PYTHONHASHSEED set' \
  benchmarks/raw/g11/formal/lmcache_cpu/*/engine.log; then
  echo 'ERROR: unstable hash warning present'
  exit 1
else
  echo 'OK: no unstable hash warning'
fi
```

### 17.4 检查进程树

```bash
jq -s 'map(.process_count) | max' \
  benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/process-rss.jsonl
```

正式值为 7。若始终为 1，monitor 只看到了 wrapper，没有看到 vLLM/EngineCore，RSS 证据无效。

---

## 18. 正确解释性能结果

### 18.1 TTFT

TTFT 是从客户端发出请求到收到第一个输出 token 的时间。回访时：

- Prefix-only 需要重新计算 7,168-token prefill；
- LMCache 从 CPU 取回 KV，再进入 decode。

本轮 CPU retrieve 更快，因此 TTFT 降低 36.43%。

### 18.2 E2E

E2E 包含 prefill/cache load、8-token decode、网络和序列化。Decode 部分两边相似，所以 E2E
相对收益小于 TTFT，但仍降低约 17.57%。

### 18.3 整段 workload 墙钟

LMCache 工作负载反而慢 13.83%。原因是前 21 个前缀都是一次性写入，每个都产生 CPU offload。
累计 store cost 约 100.68 ms，而最后只复用一次，节省的回访 prefill 时间不足以偿还全部写入。

### 18.4 冷启动

LMCache 需要加载 connector、初始化服务、建立 CPU backend 和分配内存池。正式 cold health：

```text
Prefix-only 13.849 s
LMCache     17.018 s
增加        22.88%
```

### 18.5 RSS

正式递归进程树峰值：

```text
Prefix-only ≈ 4.100 GB
LMCache     ≈ 6.045 GB
差值         ≈ 1.946 GB
```

RSS 是各进程 RSS 求和，共享页可能重复计数，所以不能当精确物理占用。它用于验证 LMCache
进程树确实出现约 2 GB 额外常驻内存；传输 token/size 日志才是 offload 容量的主证据。

### 18.6 什么时候可能值得启用

更可能受益：

- 长 prefix；
- GPU KV 容量小于活跃工作集；
- 相同 prefix 被逐出后仍会重复访问；
- CPU 带宽高；
- 重新 prefill 代价高于 cache load；
- 有合理的 cache admission，避免保存大量一次性前缀。

更可能不值得：

- prefix 很短；
- 工作集完全放得进 GPU；
- 每个 prefix 只访问一次；
- CPU 内存紧张或 NUMA 很远；
- offload 阻塞关键路径；
- 高并发传输争用 CPU/PCIe 带宽。

---

## 19. 第一次正式矩阵为什么失败

第一次正式矩阵功能数据全部满足：Prefix-only 为 0、LMCache 为 7167、store/retrieve 和带宽
都完整，但最终 `pass=false`，原因是：

```text
cpu_rss_growth_too_small_for_observed_store
```

### 19.1 错误假设

初版 monitor 认为外层 runner 与 vLLM 都在同一 process group：

```text
monitor process group of wrapper PID
```

实际生命周期：

```text
formal runner
  └── KVForge CLI supervisor
        └── vLLM APIServer     # start_new_session=True
              └── EngineCore   # multiprocessing child
```

新 session 会有新 process group。初版只采到 CLI wrapper，`max_process_count=1`，峰值约 30 MB，
自然看不到模型和 2 GiB CPU pool。

### 19.2 修复

从 wrapper PID 递归查询 descendants：

```text
root
+ root.children(recursive=True)
```

是否换 session 不影响父子关系。新增测试创建 `start_new_session=True` 子进程，确认 sampler 仍
捕获 child PID。

### 19.3 为什么失败数据不删除

它证明一个实验方法错误真实发生过，并说明为什么不能接受旧 RSS 结论。失败保存在：

```text
artifacts/g11_process_group_rss_failure.json
artifacts/g11_process_group_rss_failure_analysis.json
artifacts/g11_process_group_rss_failure_environment.json
benchmarks/raw/g11/failures/process_group_rss/
```

正式成功矩阵使用修复后的 commit、全新路径和 6 次全新冷启动，没有修改旧记录。

---

## 20. 当前官方部署模式与本章边界

当前 LMCache 官方 quickstart 列出两种 vLLM 模式：

- Multiprocess（MP）：推荐；LMCache 是独立服务，可提供管理/观测接口，并让多个 engine 共享；
- In-process：LMCache 在 vLLM 进程内运行，适合单命令、单节点实验。

官方文档：

- <https://docs.lmcache.ai/getting_started/quickstart.html>
- <https://docs.lmcache.ai/kv_cache/storage_backends/cpu_ram.html>

G11 是 in-process dynamic connector。它没有证明：

- `LMCacheMPConnector`；
- 多 vLLM engine 共享；
- engine 崩溃后 cache 继续存在；
- 跨机或远端 KV；
- disaggregated prefill；
- 独立 LMCache HTTP 管理与 metrics 服务；
- 生产多租户隔离。

如果下一阶段目标是生产化，MP 必须作为独立实验，不应只把 connector 名改掉就宣称完成。

---

## 21. 常见故障：按症状定位

### 21.1 `ModuleNotFoundError: lmcache`

先确认使用的 Python：

```bash
which python
../.venv-vllm/bin/python -c 'import sys; print(sys.executable)'
../.venv-vllm/bin/python -m pip show lmcache
```

常见原因是用系统 Python 启动 runner，而 LMCache 安装在 `.venv-vllm`。

### 21.2 `lmcache.c_ops` 导入失败

执行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -c 'import lmcache.c_ops; print("ok")'
```

若清除 `LD_LIBRARY_PATH` 后恢复，问题来自 ADS/其他软件注入的动态库。若仍失败，检查 LMCache
wheel、Python、CUDA 和平台兼容性，不要用纯 Python import 成功代替 native op 验证。

### 21.3 日志警告 `PYTHONHASHSEED` 未设置

确认配置确实有 `lmcache_config_file`，并查看 unit test：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_vllm_engine.py
```

不要只在当前 shell 临时 `export` 后忘记正式 runner。KVForge engine builder 应对子进程稳定
设置 `PYTHONHASHSEED=0`。

### 21.4 connector 启动了，但没有 `LocalCPUBackend`

检查：

```bash
rg -n 'Loading LMCache config file|Creating LMCacheEngine with config|Created backend' \
  benchmarks/raw/g11/server_logs/qwen-g11-lmcache-cpu-single.log
```

确认：

```yaml
local_cpu: true
max_local_cpu_size: 2.0
```

以及 `LMCACHE_CONFIG_FILE` 指向绝对存在的 YAML。

### 21.5 有 store，没有 retrieve

可能原因：

1. 回访前目标仍在 GPU；
2. filler 不互异，没有制造容量压力；
3. CPU pool 太小，目标也被 LMCache LRU 逐出；
4. prompt 没有按 chunk 对齐；
5. hash namespace 或 seed 改变；
6. 回访 token 与首次 token 实际不同。

依次检查：

```bash
jq '.methodology' artifacts/g11_lmcache_cpu_offload_matrix.json
rg 'GPU KV cache size' benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/engine.log
rg -c 'Stored 7168' benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/engine.log
rg -c 'Retrieved 7168' benchmarks/raw/g11/formal/lmcache_cpu/repeat-01/engine.log
```

### 21.6 Prefix-only 回访仍有 cached token

这表示 P0 没被完全逐出。不要继续声称 CPU 扩容成功。可在 smoke 中增加 filler，但要保证：

- LMCache CPU pool 仍能放下整个工作集；
- 两个 variant 使用同一工作集；
- 正式门槛根据实际 GPU capacity 重新计算；
- 不超过模型 max context；单请求长度仍要小于 8,192。

### 21.7 LMCache CPU 池 OOM 或被系统杀死

检查 host 内存：

```bash
free -h
ps -eo pid,ppid,rss,cmd --sort=-rss | head
dmesg | tail
```

不要在共享机器上盲目把 `max_local_cpu_size` 调到几十 GiB。先按 KV 公式计算需求，保留系统、
模型进程和其他用户的安全余量。

### 21.8 `/metrics` 没有 external counter

确认服务开启：

```yaml
enable_kv_cache_metrics: true
kv_cache_metrics_sample: 1.0
```

再查看原始 metrics：

```bash
curl --noproxy '*' -s http://127.0.0.1:8274/metrics | \
  rg 'prefix_cache|external_prefix'
```

不同 vLLM 版本的 metric 名可能变化。版本升级后应更新 parser 测试和正式 gate，不能把缺失
counter 当作 0 命中。

### 21.9 本地请求得到代理 502

使用：

```bash
curl --noproxy '*' http://127.0.0.1:8274/health
```

KVForge 的 Python health/client 路径已禁用环境代理；手写脚本也应避免把 localhost 发往桌面
HTTP proxy。

### 21.10 端口 8274 被占用

```bash
ss -ltnp | rg ':8274'
```

先确认是否是你自己遗留的 vLLM。正常发送 TERM：

```bash
kill -TERM <PID>
```

等待子进程退出并检查 GPU：

```bash
nvidia-smi
```

不要随意终止其他用户的进程。

### 21.11 正式 runner 说输出已存在

这是防覆盖保护。指定新的 `--raw-root`、`--output`、`--processed-output` 和
`--environment-output`。不要删除旧失败或正式证据。

### 21.12 正式 runner 说 worktree dirty

```bash
git status --short
git diff
git diff --cached
```

确认改动内容，完成测试并有意提交。不要为跑实验使用 `git reset --hard` 丢弃用户改动。

### 21.13 RSS `max_process_count=1`

这正是首次正式失败。说明 sampler 没跟到新 session 的 vLLM 和 EngineCore。运行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_g11_runner.py
```

并确认正式 `process-rss.jsonl` 的 process count 大于 1。

### 21.14 vLLM 自动关闭 Hybrid KV Cache Manager

当前 dense Qwen + LMCache connector 日志可能说明 connector 不支持 hybrid cache manager，vLLM
转为非 hybrid。对本轮 uniform-attention Qwen 不构成失败，但若换成 hybrid-attention 模型，必须
重新查版本支持并做正确性/容量实测，不能沿用本轮结论。

---

## 22. 一次完整的人工验收清单

在报告中把 G11 标为完成前，逐项回答：

### 代码

- [ ] `ServeConfig` 能表达独立 KV transfer config；
- [ ] LMCache YAML 路径会解析成绝对路径；
- [ ] connector、role 和文件存在性有校验；
- [ ] engine command 实际包含 `--kv-transfer-config`；
- [ ] 子进程有 `LMCACHE_CONFIG_FILE`；
- [ ] 子进程有 `PYTHONHASHSEED=0`；
- [ ] stream request 保存 TTFT/E2E/cached token；
- [ ] parser 能区分 native 与 external counter；
- [ ] parser 能提取 store/retrieve token、size、cost、bandwidth；
- [ ] RSS sampler 递归跟踪新 session descendants。

### 实验

- [ ] 两个 variant 参数除 LMCache 外一致；
- [ ] 每个 variant 至少 3 次独立启动；
- [ ] 每轮工作集大于日志中的 GPU KV 容量；
- [ ] Prefix-only 目标确实被逐出；
- [ ] LMCache external hit 达门槛；
- [ ] engine log 确认 LocalCPUBackend；
- [ ] store 总量覆盖整个唯一工作集；
- [ ] retrieve 覆盖目标前缀；
- [ ] 带宽为真实日志值，不是理论 PCIe 带宽；
- [ ] 无 hash seed 警告；
- [ ] 所有请求 status 为 ok。

### 证据

- [ ] artifact 记录真实 commit；
- [ ] environment lock 有 pip check 和 freeze；
- [ ] model snapshot 文件有 SHA-256；
- [ ] request JSONL 每轮 22 行；
- [ ] engine log、RSS JSONL、record 能互相追溯；
- [ ] processed 与正式 artifact 一致；
- [ ] 首次失败没有被覆盖；
- [ ] 报告写出收益、成本和不能外推的范围；
- [ ] 教程能让新人从 smoke 走到正式验收。

---

## 23. 实验记录模板

复制下面模板到自己的实验日志：

```text
实验名称：
日期：
操作者：
Git branch：
Git commit：
Git worktree 是否干净：

硬件：
GPU：
GPU driver：
Host RAM：
NUMA：

模型：
Snapshot revision：
模型 dtype：
KV dtype：
layers / kv_heads / head_dim：
手算 bytes/token：

vLLM 版本：
LMCache 版本：
Torch / CUDA：
pip check：

Variant：
GPU KV capacity token：
CPU pool GiB：
chunk size：
prompt len：
filler count：
working set token：
working set 是否超过 GPU capacity：

Prefix-only cached token（三轮）：
LMCache cached token（三轮）：
External hit（三轮）：
Store token/size/cost/bandwidth：
Retrieve token/size/cost/bandwidth：

Prefix-only TTFT mean/stdev：
LMCache TTFT mean/stdev：
Prefix-only E2E mean/stdev：
LMCache E2E mean/stdev：
整段 workload 变化：
冷启动变化：
RSS 变化：

失败与异常：
失败 artifact：
修复 commit：
重跑是否使用全新目录：

结论：
适用范围：
不能外推：
下一步：
```

---

## 24. 小练习

### 练习 1：手算不同模型的 KV

假设模型有 32 层、8 个 KV head、head dimension 128、BF16。计算每 token KV 字节数。

提示：

```text
2 × 32 × 8 × 128 × 2
```

再计算 16K context、并发 8 的理论 KV 总量。注意并发请求不共享 prefix 时要乘 8。

### 练习 2：设计一个不成立的实验

只请求同一个 4K prompt 两次。写出至少两个无法证明 CPU offload 的原因。

参考方向：GPU 仍命中、工作集没有超过 GPU 容量、没有 external counter、没有 retrieve log。

### 练习 3：改变 filler 数

分别计算 filler 为 10、16、20、24 时工作集 token 和 GiB。判断：

- 是否超过 128,192-token GPU 容量；
- 是否低于 2 GiB CPU pool；
- 哪些可以形成有效窗口。

不要直接运行可能超过 CPU 池的配置，先计算。

### 练习 4：解释正负结果并存

用自己的话解释：为什么 LMCache 回访 TTFT 更快，但整个 22-request workload 更慢？

### 练习 5：验证失败证据

比较成功和首次失败的 process RSS：

```bash
jq '.records[0].process_rss' artifacts/g11_lmcache_cpu_offload_matrix.json
jq '.records[0].process_rss' artifacts/g11_process_group_rss_failure.json
```

说明 `max_process_count` 为什么决定旧 RSS 是否可信。

### 练习 6：设计 MP 后续实验

不需要立刻实现，先写实验计划。至少包含：

- 独立 LMCache server 生命周期；
- vLLM connector 配置；
- 两个 engine 是否共享同一 prefix；
- engine 崩溃后 cache 是否保留；
- server health/metrics；
- 多进程 hash/namespace；
- CPU 容量与并发压力；
- 与本轮 in-process baseline 的公平变量控制。

---

## 25. 验收问答

### Q1：第二次请求 cached 4,095 token，能否证明 LMCache？

不能。它可能是 GPU Prefix Cache。必须查看 external counter、LMCache retrieve log，并最好先
让工作集超过 GPU 容量。

### Q2：为什么 Prefix-only 也必须开启 prefix caching？

E10 比较的是 Prefix Cache only 与 Prefix Cache + CPU offload。Baseline 保留原生能力，才能
回答外部容量层的增量价值。

### Q3：为什么并发设为 1？

本轮要构造可解释的 LRU 顺序。并发会使完成顺序、调度和逐出顺序变复杂。高并发性能属于后续
矩阵，不能替代容量正确性基线。

### Q4：为什么输出只有 8 token？

E10 关注长 prefix 的 prefill/cache load。固定短输出减少 decode 噪声，并让 TTFT/E2E 差异更
容易归因。它不能代表长 decode 流量。

### Q5：为什么 `cached_prompt_tokens=7167` 而不是 7168？

API/Prometheus 在生成边界只计 7,167 个可复用 prompt token；LMCache 仍识别并搬运完整 7,168
token chunk 序列。两个口径都保留，不能互相替代。

### Q6：store bandwidth 为什么不是 PCIe 理论带宽？

日志带宽包含 LMCache 实际 tensor transfer 路径和计时口径。它是应用层实测值；理论硬件带宽
只能作为上界背景，不能写成实验结果。

### Q7：为什么 LMCache 进程树峰值增加接近 2 GB？

配置创建 2.0 GiB LocalCPUBackend，正式递归 RSS 比 baseline 高约 1.946 GB。RSS 有共享页
重复计数风险，所以用作旁证；1.722 GiB store log 和 150,528 token 是主容量证据。

### Q8：G11 通过是否意味着应默认开启 LMCache？

不意味着。容量和回访延迟通过；冷启动、内存和一次性写入成本也增加。是否默认开启取决于真实
prefix 长度、复用间隔、工作集、CPU/NUMA、并发和服务 SLO。

### Q9：本轮是否为生产推荐 MP 模式？

不是。本轮是 in-process dynamic connector。当前官方文档推荐 MP 作为更完整的部署模式；要
声明 MP 支持必须单独实现和实测。

### Q10：为什么失败矩阵也提交到 Git？

因为失败发生在正式方法学 gate，解释了为什么旧 RSS 不能被接受。保留原始失败能防止未来把
错误数据重新包装成成功证据。

---

## 26. 代码与证据地图

### 实现

```text
kvforge/runtime/config.py
  ServeConfig、路径解析、connector/role/file 校验

kvforge/serve/vllm_engine.py
  --kv-transfer-config、LMCACHE_CONFIG_FILE、PYTHONHASHSEED

kvforge/benchmark/runner.py
  公共 streaming completion request 与 TTFT/E2E/cached-token 记录

kvforge/benchmark/lmcache_offload.py
  eviction workload、counter/log/capacity parser、request JSONL

scripts/run_g11_lmcache_matrix.py
  独立冷启动、递归 RSS、provenance、gate、聚合与防覆盖
```

### 配置

```text
configs/serve/qwen_g11_prefix_only.yaml
configs/serve/qwen_g11_lmcache_cpu.yaml
configs/lmcache/g11_cpu_offload.yaml
```

### 测试

```text
tests/unit/test_lmcache_offload.py
tests/unit/test_g11_runner.py
tests/unit/test_runtime_config.py
tests/unit/test_vllm_engine.py
```

### 正式证据

```text
artifacts/g11_lmcache_cpu_offload_matrix.json
artifacts/g11_environment_lock.json
benchmarks/processed/g11_lmcache_cpu_offload_matrix.json
benchmarks/raw/g11/formal/
reports/g11_lmcache_cpu_offload_report.md
```

### 失败证据

```text
artifacts/g11_process_group_rss_failure.json
artifacts/g11_process_group_rss_failure_analysis.json
artifacts/g11_process_group_rss_failure_environment.json
benchmarks/processed/g11_process_group_rss_failure.json
benchmarks/raw/g11/failures/process_group_rss/
```

---

## 27. 本章最终结论

本章从 KV Cache 原理、字节公式、chunk/hash/LRU 开始，建立了一个可证伪的 CPU offload
实验：工作集必须超过 GPU 容量，Prefix-only 必须丢失目标，LMCache 必须通过 external
counter 和真实 retrieve log 取回目标。

当前正式结果证明：2 GiB LocalCPUBackend 能保存 150,528-token、约 1.722 GiB 的唯一工作集，
并在原生 GPU 128,192-token 容量逐出目标后取回 7,168 token。回访 TTFT/E2E 改善，但冷启动、
RSS 和整段一次性写入流量的墙钟变差。这个同时包含收益与代价的结论，才是 G11 的完整结果。

完成本章后，你不应只问“缓存有没有命中”，而应继续问：命中来自哪一层、是否真的超过原生
容量、搬运了多少数据、花了多少时间、占了多少内存、证据能否追溯、结论能否外推。
