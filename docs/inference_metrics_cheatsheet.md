# LLM Serving 指标与优化速查

## 1. 一次请求的时间线

```text
排队 -> prefill(prompt 并行计算) -> 首 token -> decode(逐 token) -> 完成
          |<------ TTFT ------>|   |<-- ITL -->|
|<---------------- end-to-end latency ---------------->|
```

- **TTFT**：请求发出到首个输出 token；受排队、prefill、调度影响，交互式应用最敏感。
- **ITL**：相邻输出 token 的时间；决定生成是否“流畅”。
- **TPOT**：首 token 后生成每个 token 的平均时间，常近似 ITL，但定义和聚合方式不同。
- **output tok/s**：时间窗口内完成的输出 token 总数；反映系统容量，不等于单请求速度。
- **QPS**：完成请求数/秒；只有请求长度分布相同时才适合横向比较。
- **p95 latency**：95% 请求不超过的端到端延迟；比均值更能暴露排队和长尾。

## 2. 如何读吞吐/延迟曲线

并发升高通常先提高 GPU 利用率和吞吐，同时增加排队与 TTFT；达到饱和点后，吞吐增长变缓而延迟陡升。生产容量不应选择“最高吞吐点”，而应选择满足 SLO 的最高吞吐点。

长 prompt 主要放大 prefill 和 TTFT；长 output 主要放大 decode 总时长与 KV cache 占用。比较框架时必须固定模型、dtype、GPU、输入/输出长度、并发、采样参数、缓存策略和 warm-up。

## 3. 常见优化及边界

| 优化 | 主要收益 | 代价/风险 | 适用场景 |
|---|---|---|---|
| prefix caching | 复用公共前缀的 KV，降低重复 prefill | 占 KV 空间；前缀不重复时收益小 | system prompt、RAG 模板、多轮会话 |
| FP8/INT8/INT4 | 减少权重流量和容量 | 精度风险、硬件/内核支持差异 | 模型权重或带宽成为瓶颈 |
| TP | 容纳更大模型、分摊计算/KV | 每层 collective 通信 | 单卡放不下或大模型计算足够重 |
| chunked prefill | 防止长 prompt 独占调度 | 调参复杂、可能改变单请求延迟 | 长短请求混合 |
| speculative decoding | 用草稿模型一次验证多个 token | 接受率低时额外开销 | 草稿准确、decode 受限 |

量化必须把“表示范围/位宽”“kernel 是否优化”“质量评测”分开。本仓库的 FP8 实验只测系统性能，没有执行困惑度或任务准确率，因此不能声称无精度损失。

投机解码的精确接收率、residual correction、期望 tokens/round 与理想化 speedup 公式见 `docs/speculative_decoding.md`。公式值是解析上界模型，不等于端到端服务实测。

## 4. 公平 benchmark 清单

1. 固定模型 revision、GPU、框架版本、dtype/quantization。
2. 明确 warm-up 是否计入，正式统计前先触发 JIT/CUDA graph。
3. 默认使用不同 prompt，避免无意测到 prefix cache；测缓存时再显式使用相同前缀。
4. 固定 input/output token 数，关闭 EOS 提前结束。
5. 同时报 TTFT、ITL、tokens/s、QPS、p95 和失败数。
6. 保存原始 CSV、请求级 JSON、server log 和启动参数。
7. 重复多次并报告分布；本仓库当前是单轮工程基线，仍需重复种子/重复轮次才能做稳定性结论。

## 5. 本机可复现实例

```bash
# vLLM/SGLang：相同客户端、唯一 prompt、4 个预热请求
.venv-vllm/bin/python scripts/run_framework_comparison.py

# vLLM BF16/FP8 与 prefix cache on/off
.venv-vllm/bin/python scripts/run_vllm_optimization_benchmarks.py
```

结果分别见 `benchmarks/vllm_vs_sglang.csv`、`benchmarks/quantization_comparison.csv` 和 `benchmarks/prefix_cache_comparison.csv`。

官方参考：[SGLang benchmark serving 指南](https://docs.sglang.ai/developer_guide/bench_serving)、[vLLM GPU 安装指南](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html)。
