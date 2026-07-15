# Day 38：vLLM 推理服务与性能实验报告

## 结论摘要

vLLM 0.25.1 OpenAI-compatible server 已在两张 RTX PRO 6000 Blackwell 上真实启动并完成三组受控实验。所有正式请求成功，无 OOM。

关键结论：

- 并发 1→32 时，TP1 输出吞吐从 647.3 提升到 17,422.9 tok/s（26.9×），平均 TTFT 从 4.85 增到 18.72 ms。
- 输入长度 128→4096 时，平均 TTFT 从 8.62 增到 18.32 ms，而 ITL 约保持 1.64–1.66 ms，清楚区分了 prefill 与 decode 成本。
- 同一 workload 下 TP2 为 2103.8 tok/s，低于 TP1 的 2328.8 tok/s 约 9.7%；0.5B 小模型不够大，通信成本超过切分收益。
- TP2 把日志中的总 KV capacity 从 6,464,752 提升到 13,034,720 tokens，说明 TP 的容量价值和吞吐价值必须分别判断。

## 实验环境

| 项目 | 值 |
|---|---|
| GPU | 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition，97,887 MiB/卡 |
| vLLM | 0.25.1+cu129 |
| PyTorch（推理环境） | 2.11.0+cu129 |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct |
| dtype | bfloat16 |
| max model length | 8192 |
| GPU memory utilization | 0.8 |
| 请求 | greedy、ignore EOS、固定 128 output tokens |

## TP1 vs TP2

输入 128、输出 128、并发 4、16 请求：

| TP | output tok/s | req/s | mean TTFT | mean ITL | p95 latency | peak/卡 | 总峰值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2328.8 | 18.19 | 8.32 ms | 1.66 ms | 222.46 ms | 79,623 MiB | 79,626 MiB |
| 2 | 2103.8 | 16.44 | 8.33 ms | 1.84 ms | 245.43 ms | 81,541 MiB | 163,082 MiB |

TP2 的模型权重每卡约减半，但服务会按 `gpu_memory_utilization` 把空余显存规划为 KV blocks，所以不能仅凭 `nvidia-smi` 峰值判断“模型切分是否省内存”。本实验的 TP2 主要增加容量，未增加小模型吞吐。

## 并发扫描

| concurrency | output tok/s | mean TTFT | mean ITL | p95 latency |
|---:|---:|---:|---:|---:|
| 1 | 647.3 | 4.85 ms | 1.52 ms | 198.32 ms |
| 4 | 2330.8 | 7.96 ms | 1.66 ms | 219.36 ms |
| 8 | 4716.6 | 12.04 ms | 1.60 ms | 220.04 ms |
| 16 | 9134.3 | 13.02 ms | 1.64 ms | 223.97 ms |
| 32 | 17,422.9 | 18.72 ms | 1.68 ms | 235.86 ms |

当前范围仍处在吞吐快速上升区，没有到饱和拐点。吞吐与延迟同时上升不是矛盾：continuous batching 提高 GPU 利用率，但请求等待调度和批内工作也增加。

## Context length 扫描

固定并发 4：

| input tokens | output tok/s | mean TTFT | mean ITL | p95 latency |
|---:|---:|---:|---:|---:|
| 128 | 2327.2 | 8.62 ms | 1.66 ms | 221.72 ms |
| 512 | 2312.1 | 10.19 ms | 1.65 ms | 221.60 ms |
| 2048 | 2283.3 | 14.28 ms | 1.65 ms | 227.79 ms |
| 4096 | 2248.4 | 18.32 ms | 1.64 ms | 231.95 ms |

prompt 变长增加 prefill 计算，因此 TTFT 明显上升；固定 128-token decode 的 ITL 基本不变。输出吞吐略降，原因是每批请求还要承担更多 prefill 工作和更大的 KV 读写集合。

## 启动故障与工程修复

1. vLLM 0.25.1 删除旧的 `--disable-log-requests`，改用 `--no-enable-log-requests`。
2. SOCKS5 代理需要 `socksio`；localhost 健康检查必须绕过代理，否则收到代理 502。
3. 未激活 virtualenv 时 FlashInfer JIT 找不到 `.venv-vllm/bin/ninja`；启动脚本显式补 PATH。
4. 本机 P2P 路径不稳定；TP2 使用 `NCCL_P2P_DISABLE=1`，并禁用 vLLM custom all-reduce，回退 PyNCCL 后成功。
5. greedy workload 不需要 FlashInfer 随机 sampler；禁用无关首次 JIT，减少启动噪声。

这些失败均保留在 `benchmarks/vllm_logs/`，没有从最终报告中隐藏。

## 验收结论

- OpenAI-compatible server：通过。
- 流式 TTFT/ITL/TPOT/tokens/s/p95：通过。
- concurrency/context/TP 对照：通过。
- KV cache 公式与脚本估算：通过，见 `docs/kv_cache_memory_estimator.md`。
- 限制：只使用 0.5B 模型；TP2 结论不能外推到无法单卡容纳的大模型。
