# vLLM 服务与 Benchmark 实战教程

## 1. 环境隔离

本仓库的训练环境使用 CUDA 13.0，而 vLLM 0.25.1 的官方 x86_64 wheel 使用 CUDA 12.9。NVIDIA driver 向后兼容该运行时，因此独立安装：

```bash
python -m venv .venv-vllm
.venv-vllm/bin/python -m pip install --upgrade pip
.venv-vllm/bin/python -m pip install \
  'https://github.com/vllm-project/vllm/releases/download/v0.25.1/vllm-0.25.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl' \
  --extra-index-url https://download.pytorch.org/whl/cu129
.venv-vllm/bin/python -m pip install socksio
```

最后一项是本机 SOCKS5 代理所需；没有 SOCKS 代理时可以省略。不要把推理框架直接装进训练环境，否则 torch/CUDA/NCCL 依赖升级会让此前 benchmark 失去可复现性。

## 2. 启动服务

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct \
TP=1 \
PORT=8000 \
DTYPE=bfloat16 \
MAX_MODEL_LEN=8192 \
GPU_MEMORY_UTILIZATION=0.8 \
inference/vllm_bench/run_server.sh
```

脚本显式处理了三个本机问题：

1. 把 `.venv-vllm/bin` 加入 `PATH`，使 FlashInfer JIT 能找到 `ninja`；
2. TP2 设置 `NCCL_P2P_DISABLE=1` 并禁用 custom all-reduce，使用本机已验证的 PyNCCL 回退；
3. greedy benchmark 禁用无关的 FlashInfer top-k/top-p sampler JIT。

健康检查：

```bash
NO_PROXY=127.0.0.1,localhost curl http://127.0.0.1:8000/health
NO_PROXY=127.0.0.1,localhost curl http://127.0.0.1:8000/v1/models
```

全局代理若未排除 localhost，会让本地健康检查收到代理返回的 502；这不代表服务本身失败。

## 3. 单次压测

```bash
.venv-vllm/bin/python inference/vllm_bench/run_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --model infra-qwen \
  --tensor-parallel-size 1 \
  --input-len 128 \
  --output-len 128 \
  --concurrency 4 \
  --requests 16 \
  --output benchmarks/manual_vllm.csv
```

prompt 以 token ID 数组发送，输入长度不会受字符串 BPE 合并影响。每个请求使用 SSE 流式响应：

```text
request start
  → first non-empty token: TTFT
  → subsequent token arrival gaps: ITL
  → final response: end-to-end latency
```

`TPOT = (latency - TTFT) / (output_tokens - 1)`。整个 workload 的 `output_tokens / wall_time` 是服务总输出吞吐，不能用单请求 `1 / ITL` 替代。

## 4. 一键受控矩阵

```bash
.venv-vllm/bin/python scripts/run_vllm_benchmarks.py
```

脚本自动启动/等待/停止服务，并生成三组 one-factor-at-a-time 实验：

- TP1 vs TP2：固定输入、输出、并发、dtype 和显存利用率；
- concurrency 1/4/8/16/32：其余参数固定；
- context 128/512/2048/4096：其余参数固定。

若 TP1 已完成、仅需从 TP2 恢复：

```bash
.venv-vllm/bin/python scripts/run_vllm_benchmarks.py --only-tp2
```

## 5. 指标如何解释

- TTFT 主要包含排队、tokenization、prefill 和首次调度；长 prompt 通常提高 TTFT。
- ITL/TPOT 主要反映 decode，每次只生成一个 token，但持续读取 KV cache。
- 并发提高使 continuous batching 更充分，总吞吐上升；排队和更大的 batch 又会提高尾延迟。
- TP 对大模型可能是“能否装下”的必要条件；对 0.5B 小模型，跨卡通信很可能超过矩阵切分收益。
- `gpu_memory_utilization=0.8` 会让引擎主动把约 80% 单卡显存规划给权重、图和 KV blocks，因此 TP2 的总显存接近两倍并非泄漏，而是换取更大的 KV 容量。

## 6. 代码编写思路

`run_server.sh` 只负责可复现配置和兼容性环境；`run_benchmark.py` 只负责协议与指标；`run_vllm_benchmarks.py` 负责实验矩阵和进程生命周期。三层分离后：

- 服务参数改变不会污染统计逻辑；
- benchmark 可复用到 SGLang 的 OpenAI endpoint；
- 自动矩阵能确保失败时仍清理进程；
- 原始逐请求 JSON 与汇总 CSV 同时保留，方便审计异常值。

## 7. 官方参考

- [vLLM GPU 安装指南](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html)
- [vLLM 官方文档](https://docs.vllm.ai/)

## 8. 高级部署与异步调度

启动脚本还支持 `PP`、`DP`、`ENABLE_EXPERT_PARALLEL`、`ASYNC_SCHEDULING`、`SPECULATIVE_CONFIG`、`HOST` 和 `API_KEY`。高级配置不能只看进程是否启动：TP/EP 要检查 head/expert 映射，量化要检查实际 kernel 与质量，异步调度要做 on/off 单变量 A/B。

详细说明：

- `docs/advanced_parallel_quantization_serving.md`
- `docs/vllm_async_scheduling.md`
- `docs/speculative_decoding.md`
