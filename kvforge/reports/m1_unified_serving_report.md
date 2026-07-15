# M1 统一推理与压测报告

日期：2026-07-15  
输入：128 token  
输出：64 token  
模型：Qwen2.5-0.5B-Instruct（BF16）  
运行：vLLM 0.25.1、`enforce_eager=true`、prefix cache on、chunked prefill on

## 1. 结论

M1 已完成 `kvforge serve | infer | bench`、Single/TP=2/独立 Replica DP=2、请求级
JSONL/Parquet、NVML 时序采样和 SLO Goodput 聚合。

在 concurrency=32 时：

- Single：4151.30 output tok/s；
- TP=2：3460.14 output tok/s，相对 Single -16.6%；
- DP=2：4671.09 output tok/s，相对 Single +12.5%。

当前 0.5B 模型单卡可完整驻留，PHB 互联且 TP 使用 NCCL fallback，因此本轮 DP=2 的
吞吐前沿优于 TP=2。它只适用于当前模型、eager 配置与本轮单次快照，不能外推到单卡
放不下的模型。

![M1 throughput and latency](../figures/m1_throughput_latency.png)

## 2. 实验矩阵

| Mode | Concurrency | Requests | Output tok/s | p95 TTFT ms | p95 ITL ms | p95 E2E ms | Goodput req/s | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 1 | 16 | 171.94 | 14.60 | 5.704 | 373.40 | 2.69 | 0 |
| Single | 8 | 16 | 1158.47 | 23.88 | 6.341 | 417.39 | 18.10 | 0 |
| Single | 32 | 64 | 4151.30 | 42.10 | 7.368 | 505.23 | 64.86 | 0 |
| TP=2 | 1 | 16 | 125.75 | 11.05 | 8.081 | 519.02 | 1.96 | 0 |
| TP=2 | 8 | 16 | 879.97 | 30.46 | 8.635 | 571.59 | 13.75 | 0 |
| TP=2 | 32 | 64 | 3460.14 | 51.50 | 8.668 | 591.38 | 54.06 | 0 |
| DP=2 | 1 | 16 | 174.00 | 16.29 | 5.730 | 377.33 | 2.72 | 0 |
| DP=2 | 8 | 16 | 1234.62 | 21.87 | 6.147 | 403.95 | 19.29 | 0 |
| DP=2 | 32 | 64 | 4671.09 | 42.52 | 6.527 | 438.25 | 72.99 | 0 |

9 组共 192 个正式请求全部成功，并全部满足当前 SLO：TTFT≤100 ms、request mean
ITL≤10 ms、E2E≤5000 ms。

## 3. 放置方式

- Single：GPU0 一个完整实例；GPU1 保持空闲。
- TP=2：一个实例跨 GPU0/1，显式 `NCCL_P2P_DISABLE=1` 与
  `--disable-custom-all-reduce`。
- DP=2：GPU0 和 GPU1 各一个完整独立实例，由 KVForge Round-Robin 代理暴露统一
  OpenAI-compatible endpoint。非 MoE 模型不使用 vLLM 内部 DP 参数。

NVML 峰值显存约为 Single 25.15 GiB（GPU0）、TP=2 25.54 GiB/卡、DP=2
25.15 GiB/卡。DP 用两份权重和两份 KV pool 换取无逐层 TP collective 的并发吞吐。

## 4. 指标与 artifact

每个请求保存 TTFT、token arrival、ITL、TPOT、E2E、prompt/completion token、endpoint、
状态和错误。每次运行同时保存：

- `*-requests.jsonl`：人可读请求级原始数据；
- `*-requests.parquet`：列式请求级数据；
- `*-nvml.jsonl`：GPU 显存、利用率、功率、温度和时钟时序；
- `*-summary.json`：p50/p95/p99、吞吐、Goodput、完整配置和 Git commit；
- `benchmarks/processed/m1_placement_summary.parquet`：9 组聚合表。

## 5. 证据边界

- 为先验证统一运行时正确性，本轮固定 `enforce_eager=true`；CUDA Graph/compile 对照留给
  后续消融。
- prompt 使用精确 token-id 列表且每个请求 token id 不同，避免把 Prefix Cache 收益
  混进放置实验。
- 每个配置目前只有一轮正式快照，没有均值/置信区间；M5 会重复多轮。
- TP 两卡 NVML 短窗口利用率不对称，不能据此单独归因；吞吐、延迟与显存是本轮主要
  放置证据。
- 0.5B 模型远小于单卡容量；单卡放不下时 DP=2 不可选，必须重新测 TP。

## 6. 复现

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m1_matrix.py   --configs configs/serve/qwen_single.yaml configs/serve/qwen_tp2.yaml configs/serve/qwen_dp2.yaml   --concurrency 1 8 32   --input-len 128 --output-len 64

python scripts/render_m1_report.py
```
