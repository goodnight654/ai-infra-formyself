# Day 45：推理优化与多框架对比报告

## 结论摘要

在同一张 RTX PRO 6000、同一 Qwen2.5-0.5B、BF16、128/128 tokens、并发 4 下，使用同一个 OpenAI streaming 客户端完成 vLLM 与 SGLang 对照。正式对照采用不同 prompt，并在计时前完成 4 个 warm-up 请求，避免把 prefix-cache 命中或首次 CUDA graph 开销混入框架结论。

正式结果如下；不要把 `inference_optimization_logs/vllm_vs_sglang_identical_prompt_anomaly.csv` 当作框架性能结论。异常文件用于教学：相同 prompt 会改变 SGLang Radix cache 的调度行为。

| 框架 | output tok/s | mean TTFT | mean ITL | p95 latency | peak GPU memory |
|---|---:|---:|---:|---:|---:|
| vLLM 0.25.1 | 2321.7 | 8.59 ms | 1.662 ms | 221.82 ms | 79,625 MiB |
| SGLang 0.5.15.post1 | 2482.3 | 10.15 ms | 1.537 ms | 206.60 ms | 80,253 MiB |

本轮 SGLang output throughput 高约 6.9%、ITL 低约 7.5%、p95 end-to-end 低约 6.9%，但 mean TTFT 高约 18.2%。16 个请求的一轮结果不足以形成通用排行榜；它的价值是展示多指标 trade-off 和可复现方法。

## vLLM 优化实验

### BF16 vs 动态 FP8 权重量化

| 配置 | output tok/s | mean TTFT | mean ITL | p95 latency | KV capacity |
|---|---:|---:|---:|---:|---:|
| BF16 | 2290.7 | 12.11 ms | 1.658 ms | 237.00 ms | 6,464,752 tokens |
| FP8 dynamic | 2498.2 | 12.32 ms | 1.509 ms | 217.65 ms | 6,491,472 tokens |

当前 workload 下 FP8 的 output throughput 提升约 9.1%，ITL 下降约 8.9%。两者都以 `gpu_memory_utilization=0.8` 预留 KV blocks，因此 `nvidia-smi` 峰值接近；服务日志中的 KV capacity 只增加约 0.4%。0.5B 模型权重很小，不能据此推断大模型的内存收益。

本实验没有质量集、困惑度或下游任务评测；它只证明 FP8 路径可运行且此硬件/workload 上更快，**不证明精度无损**。

### Prefix cache on/off

16 个请求复用 4096-token prefix，单并发、输出 16 tokens：

| 配置 | output tok/s | mean TTFT | p95 latency |
|---|---:|---:|---:|
| on | 521.4 | 9.04 ms | 34.87 ms |
| off | 372.3 | 21.53 ms | 46.75 ms |

开启后 mean TTFT 降低约 58.0%，output throughput 提高约 40.1%。这是真正的重复前缀场景；若用户 prompt 早期就不同，命中率和收益会下降。

## 框架对比方法

- 固定 GPU=1、模型、BF16、input=128、output=128、concurrency=4、requests=16。
- prompt token ID 按请求变化，阻止隐式 prefix 复用。
- 4 个请求 warm-up 不计时、不计 GPU peak，且使用正式请求 ID 区间之外的 prompt，避免 warm-up 造成缓存命中。
- 客户端按流式 usage 计算输出 token；同时保存请求级 JSON。
- vLLM 使用 0.8 GPU memory utilization；SGLang 使用 0.8 static memory fraction。两者内存策略语义并不完全相同，因此显存只作运行配置证据，不作绝对优劣结论。

## 工程排障记录

1. ADS 注入的 `LD_LIBRARY_PATH` 使 SGLang 安装阶段的 `libcrypto/pkg-config` 失效；用 `env -u LD_LIBRARY_PATH` 创建隔离环境，并在启动脚本中清除该变量。
2. 本机 SOCKS 代理要求安装 `socksio`，localhost 健康检查显式绕过代理。
3. 首轮相同 prompt 对照中，SGLang 有 4 个请求出现约 4.4 秒 TTFT。server log 显示 Radix cache 命中后调度行为改变。正式脚本增加 `--unique-prompts --warmup-requests 4`，并保留异常证据。
4. 框架版本、CUDA build 不完全相同（vLLM cu129，SGLang 环境 cu130），结论只代表本机可复现快照，不是通用排行榜。

## 验收结论

- vLLM FP8 与 prefix caching 优化：通过。
- SGLang OpenAI-compatible serving：通过。
- 公平框架对照与原始证据：通过。
- 指标、量化、缓存适用边界说明：通过。
- TensorRT-LLM 未安装；投机解码后续已补齐配置、接收公式和 correctness 测试，但仍没有 target/draft 服务性能 A/B，未伪造结果。
