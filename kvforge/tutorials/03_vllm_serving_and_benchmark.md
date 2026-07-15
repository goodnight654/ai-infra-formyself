# 第 3 章：vLLM Serving、Single/TP/DP 与请求级压测

## 3.1 本章目标

学完后你应能：

- 用一份 YAML 配置启动 OpenAI-compatible vLLM 服务；
- 理解 Single、TP=2 和两个独立 Replica DP=2 的进程/GPU 放置；
- 使用 `kvforge infer` 做离线生成；
- 使用 `kvforge bench` 保存请求级 JSONL、Parquet 和 NVML 时序；
- 区分 TTFT、ITL、TPOT、E2E、吞吐和 Goodput；
- 根据模型能否单卡驻留和实测结果选择 TP 或 DP；
- 安全停止服务，不留下孤儿 GPU 进程。

## 3.2 Serving 与 Offline Inference 的区别

Offline Inference 在一个 Python 进程里创建 `LLM` 对象、一次传入一组 prompt、拿到结果
后退出。它适合批处理、rollout 和 smoke test。

Online Serving 启动常驻 HTTP 服务，客户端可并发发请求。vLLM 调度器会把不同请求的
prefill/decode 动态组成 batch。KVForge 暴露 OpenAI-compatible `/v1/completions`，
因此同一个 benchmark client 可以测试三种放置。

## 3.3 安装 M1 依赖

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/python -m pip install -e '.[benchmark]'
```

关键依赖：

- `aiohttp`：并发 HTTP/SSE 客户端和 DP 代理；
- `pyarrow`：写入请求级与聚合 Parquet；
- `nvidia-ml-py`：NVML 显存、利用率、功率、温度和时钟采样；
- `PyYAML`：读取统一配置。

验证：

```bash
../.venv-vllm/bin/kvforge --help
../.venv-vllm/bin/python - <<'PY'
import aiohttp, pyarrow, pynvml, yaml
print("M1 dependencies are available")
PY
```

## 3.4 读懂统一 YAML

以 `configs/serve/qwen_single.yaml` 为例：

```yaml
model:
  path: <local snapshot>
  served_name: kvforge-qwen
  dtype: bfloat16
  max_model_len: 4096

serve:
  parallel_mode: single
  port: 8200
  tensor_parallel_size: 1
  data_parallel_size: 1
  cuda_devices: [0]
  gpu_memory_utilization: 0.25
  enable_prefix_caching: true
  enable_chunked_prefill: true
  enforce_eager: true

benchmark:
  input_len: 128
  output_len: 64
  concurrency: 4
  requests: 16
  warmup_requests: 4
```

配置加载器会：

1. 相对路径以 YAML 所在目录为基准；
2. 用 `abspath` 规范化 `..`，但不解析 venv symlink；
3. 验证模型目录存在；
4. 验证 Single 必须 1 GPU、TP 的设备数足够、DP 每个 Replica 有一个 GPU/port；
5. 拒绝 public DP port 与 replica port 冲突。

## 3.5 三种放置

### Single

```text
GPU0: vLLM complete model + KV pool
GPU1: idle
```

配置：`qwen_single.yaml`。它是最小通信 baseline。

### TP=2

```text
GPU0: TP rank 0 ─┐
                 ├─ one vLLM engine / one endpoint
GPU1: TP rank 1 ─┘
```

每层 attention/MLP 都可能通信。当前主机必须使用：

```text
NCCL_P2P_DISABLE=1
--disable-custom-all-reduce
```

配置：`qwen_tp2.yaml`。TP 让一个模型使用两卡总显存，但小模型未必更快。

### 独立 Replica DP=2

```text
                       ┌─ GPU0 / vLLM :8211
Client → :8200 proxy ──┤
                       └─ GPU1 / vLLM :8212
```

配置：`qwen_dp2.yaml`。每张卡保存完整权重和独立 KV pool。M1 代理使用 Round-Robin；
M2 会在相同接口上加入 Least-Queue 和 Prefix-Affinity。

本地 vLLM 0.25.1 帮助明确指出：非 MoE 模型的外部 DP 应使用独立实例，而不是 MoE
`--data-parallel-*` 参数。因此 KVForge 显式管理两个进程。

## 3.6 启动和停止服务

终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/kvforge serve \
  --config configs/serve/qwen_single.yaml
```

终端 B：

```bash
curl --noproxy '*' -sS http://127.0.0.1:8200/health
curl --noproxy '*' -sS http://127.0.0.1:8200/v1/models
```

如果桌面设置了 HTTP proxy，`--noproxy '*'` 避免本地请求被发到代理。KVForge 内部健康
检查已固定绕过代理。

停止时在终端 A 按 `Ctrl-C`。KVForge supervisor 先给服务 SIGTERM，等待优雅退出；超过
grace period 才 SIGKILL。停止后检查：

```bash
ss -ltnp | rg ':8200|:8211|:8212' || true
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

## 3.7 离线推理

```bash
env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/kvforge infer \
  --config configs/serve/qwen_single.yaml \
  --prompt 'Explain paged KV cache in one sentence.' \
  --max-tokens 16 \
  --output artifacts/m1_offline_inference.json
```

artifact 保存配置、torch/vLLM 版本、load/generation 时间、prompt、output 和状态。M1
实测 load 5.12 s、generation 0.13 s、`status=ok`。

## 3.8 请求级 Streaming 压测

服务运行时，在另一个终端执行：

```bash
env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/kvforge bench \
  --config configs/serve/qwen_single.yaml \
  --output-dir benchmarks/raw/manual-single \
  --input-len 128 \
  --output-len 64 \
  --concurrency 8 \
  --requests 16
```

请求使用 token id 列表而不是重复文本，所以 input length 精确是 128。`unique_prompts`
会给每个请求使用不同合法 token id，避免 Prefix Cache 命中污染放置比较。

SSE stream 每次收到新的 completion token 时记录相对时间。服务返回 continuous usage
counter 时，客户端用 token count 增量恢复 arrival；若一个 chunk 含多个 token，这些
token 共享到达时间，因此该 chunk 内 ITL 为 0。这是网络可观测粒度，不是 GPU 内部逐
token kernel 时间。

## 3.9 指标定义

### TTFT

Time To First Token：请求发送到收到第一个输出 token 的时间。它包括排队、prefill 和
首 token decode。长输入与排队通常使 TTFT 上升。

### ITL

Inter-Token Latency：相邻输出 token 到达的间隔。M1 报告使用每个请求的 mean ITL，再
在请求间计算 p50/p95/p99。

### TPOT

Time Per Output Token：

```text
(E2E - TTFT) / (completion_tokens - 1)
```

它是从首 token 之后到结束的平均 decode 成本。

### E2E

请求开始到 stream 完成的总时间。用户最终等待的是 E2E。

### Throughput

```text
requests/s
input tokens/s
output tokens/s
total tokens/s
```

吞吐必须和延迟一起看。高并发可能让 output tok/s 上升，但 p95 TTFT 也上升。

### Goodput

只有成功且同时满足以下条件的请求才计入：

```text
TTFT <= 100 ms
mean ITL <= 10 ms
E2E <= 5000 ms
```

```text
Goodput = good requests / measured wall time
```

若某个配置通过牺牲大量尾延迟提高总吞吐，Goodput 会揭示这一点。

## 3.10 输出文件

每次 `bench` 生成：

```text
<run-id>-requests.jsonl
<run-id>-requests.parquet
<run-id>-nvml.jsonl
<run-id>-summary.json
```

JSONL 适合逐行审计；Parquet 适合列式分析；NVML JSONL 以约 100 ms 间隔保存两张物理
GPU；summary 保存聚合指标、完整配置、artifact 路径和错误集合。

读取 Parquet：

```bash
../.venv-vllm/bin/python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq

path = next(Path('benchmarks/raw/m1/qwen-single').glob('*-requests.parquet'))
table = pq.read_table(path)
print(table.schema)
print(table.slice(0, 2).to_pylist())
PY
```

## 3.11 一键运行 M1 矩阵

```bash
env -u LD_LIBRARY_PATH \
  ../.venv-vllm/bin/python scripts/run_m1_matrix.py \
  --configs \
    configs/serve/qwen_single.yaml \
    configs/serve/qwen_tp2.yaml \
    configs/serve/qwen_dp2.yaml \
  --concurrency 1 8 32 \
  --input-len 128 \
  --output-len 64 \
  --server-timeout-sec 180

python scripts/render_m1_report.py
```

脚本对每个 mode：启动服务、等待 health、warmup、运行三档并发、写 artifact、停止服务、
等待 GPU 释放，再进入下一 mode。最终生成聚合 JSON/Parquet、报告和图。

## 3.12 M1 实测结果

| Mode | c=1 output tok/s | c=8 | c=32 | c=32 p95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| Single | 171.94 | 1,158.47 | 4,151.30 | 42.10 ms |
| TP=2 | 125.75 | 879.97 | 3,460.14 | 51.50 ms |
| DP=2 | 174.00 | 1,234.62 | 4,671.09 | 42.52 ms |

192 个正式请求全部成功并满足当前 SLO。concurrency=32 时 DP=2 相对 Single output
throughput 高约 12.5%，TP=2 相对 Single 低约 16.6%。

解释：0.5B 模型能单卡驻留，DP 把请求分给两个无逐层 collective 的实例；TP 每层通信，
而本机 PHB 且禁用了 P2P/custom all-reduce。这个结论不适用于单卡放不下的模型。

## 3.13 结果边界

- M1 固定 eager mode，CUDA Graph/compile 还未对照；
- 每组只跑一轮，尚无置信区间；
- prompt 不共享前缀，不能从 M1 推断 Prefix Cache/Router 收益；
- GPU utilization 是短窗口 NVML 采样，TP 两卡读数不对称，不能单独做瓶颈归因；
- 当前模型只有约 0.5B 参数，后续必须增加更大模型档位才能建立最终 TP/DP 决策表。

## 3.14 本章验收

- [ ] 能从 YAML 说出每种 mode 使用哪些 GPU/port；
- [ ] 能启动服务并访问 `/health`、`/v1/models`；
- [ ] 能运行离线 infer 并找到 artifact；
- [ ] 能解释 TTFT、ITL、TPOT、E2E 和 Goodput；
- [ ] 能读取一份请求级 Parquet；
- [ ] 能解释为什么本轮 DP=2 优于 TP=2；
- [ ] 停止后没有 vLLM 进程、监听端口或 GPU 占用残留。

