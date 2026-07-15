# 投机解码：接收公式、解决的问题与收益边界

投机解码解决的是 **autoregressive decode 的串行、低算术强度和 memory-bandwidth bottleneck**：普通生成每个 token 都要让 target model 做一次 decode；投机解码先让便宜的 draft model 提议 `γ` 个 token，再让 target model 用一次并行 block forward 同时验证这些位置，从一次 target 调用产出 1 到 `γ+1` 个 token。

它主要优化 decode/ITL，不直接消除长 prompt 的 prefill 成本。高并发服务已经通过 batching 把 GPU 填满时，draft 开销可能抵消收益；低 batch、target 很大、draft 很便宜且接受率高时通常更有价值。

## 1. 精确 rejection sampling

记 target model 在当前位置的采样分布为 `p(x)`，draft model 为 `q(x)`。先从 draft 采样候选 `x ~ q`，再采样 `u ~ Uniform(0,1)`。接收规则是：

```text
a(x) = min(1, p(x) / q(x))
accept iff u <= a(x)
```

若拒绝，不能简单改为从 `p` 重采样；应从 residual distribution 采样 replacement：

```text
r(x) = max(p(x) - q(x), 0)
       / sum_y max(p(y) - q(y), 0)
```

候选 token 最终获得的 accepted mass 是：

```text
q(x) * min(1, p(x)/q(x)) = min(p(x), q(x))
```

总拒绝概率是 `1 - Σx min(p(x),q(x))`。把它乘 residual distribution 后，补回 `max(p-q,0)`；因此最终分布为：

```text
min(p,q) + max(p-q,0) = p
```

这就是标准接收策略不改变 target sampling distribution 的原因。若一个 draft block 前 `n` 个候选依次被接受、第 `n+1` 个拒绝，就保留 accepted prefix，在拒绝位置输出一个 residual replacement，并丢弃更后面的候选；若 `γ` 个全部接受，再从 target 的第 `γ+1` 个分布采一个 bonus token。

## 2. Greedy 接收与随机采样接收

Greedy/temperature=0 时，调整后的 `p`、`q` 都可视为 one-hot：从左到右比较 draft token 与 target argmax，连续相等就接受；第一个不等处输出 target argmax 并停止验证后续候选。这保持 greedy target 输出完全一致。

temperature/top-k/top-p 等随机采样时，应先把相同 sampling transform 分别作用到 target/draft logits，再使用上面的 probability ratio 和 residual correction。放宽成“target probability 超过阈值就收”的 typical/lenient 策略可以提高接受率，但若没有相应校正，一般不再保证与 target 完全相同的输出分布。

当前 vLLM 0.25.1 的标准配置项是：

```text
rejection_sample_method = standard
draft_sample_method = greedy | probabilistic
```

greedy request 使用 draft token 与 target argmax 的严格匹配；随机 request 使用 rejection sampler。`probabilistic` draft 会保留完整 draft distribution 做 ratio test，但增加显存开销。

## 3. 接受率与期望产出

单位置平均接受率是 target/draft 分布的重叠：

```text
α = sum_x min(p(x), q(x))
  = 1 - 0.5 * ||p - q||_1
```

在各位置接受事件 i.i.d. 的简化假设下，一轮提议 `γ` 个 draft tokens，期望产出 token 数为：

```text
E[tokens per round]
  = 1 + α + α^2 + ... + α^γ
  = (1 - α^(γ+1)) / (1 - α)
```

`α=1` 时取极限 `γ+1`。设一个 draft decode step 的耗时是 target 单 token decode 的 `c` 倍，并假设 target 验证 `γ+1` 个位置的 wall time 近似一次 target decode，则理想化加速比为：

```text
speedup_ideal
  = (1 - α^(γ+1))
    / ((1 - α) * (1 + γ*c))
```

这个模型揭示两个必要条件：接受率必须高，且 draft 必须足够便宜。它还假设 block verification 不随 `γ` 显著变慢、生成足够长、硬件有并行余量；不能把公式输出当作 vLLM 实测。

例如 `γ=4, c=0.05`：

| 接受率 α | 期望 tokens/round | 理想化 speedup |
| ---: | ---: | ---: |
| 0.5 | 1.938 | 1.615× |
| 0.7 | 2.773 | 2.311× |
| 0.8 | 3.362 | 2.801× |
| 0.9 | 4.095 | 3.413× |

可执行校验：

```bash
python scripts/speculative_decoding_math.py \
  --acceptance-rate 0.8 \
  --draft-tokens 4 \
  --draft-cost-ratio 0.05

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q tests/test_speculative_decoding_math.py
```

测试还用一个离散分布验证了 `min(p,q) + residual = p`，不是只把公式抄进 Markdown。

## 4. 到底能提升多少

没有与模型、任务、batch 和硬件无关的固定百分比。原始论文给出的代表性结果是：

- T5-XXL 11B：翻译任务约 2.6×（随机采样）/3.4×（greedy），摘要任务约 2.3×/3.1×；论文摘要概括为 2–3×。
- Chinchilla 70B 的独立 speculative sampling 工作报告分布式 decode 约 2–2.5×。

这些是特定论文系统结果，不是本仓库实测，也不能直接外推到 Qwen2.5-0.5B 或高并发 vLLM。真实服务可能小幅加速、无变化，甚至变慢。容易变慢的情形包括：

- draft/target 对任务分布不匹配，`α` 低；
- draft 模型不够小，`c` 高；
- `γ` 太大，后段候选常因前面已拒绝而浪费；
- 高并发 continuous batching 已把 target GPU 算力吃满；
- draft 占用显存，压缩了 target KV cache capacity；
- TP/PP/EP 通信或 sampling/logprobs 成为新瓶颈；
- 输出很短，启动和首轮验证成本占主导。

## 5. vLLM 启动与正确 benchmark

draft model 示例：

```bash
SPECULATIVE_CONFIG='{"method":"draft_model","model":"/models/draft","num_speculative_tokens":4,"draft_sample_method":"greedy"}' \
MODEL=/models/target \
inference/vllm_bench/run_server.sh
```

n-gram proposer 不加载额外神经 draft 模型，适合输入/已生成文本中有重复模式的任务：

```bash
SPECULATIVE_CONFIG='{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}' \
MODEL=/models/target \
inference/vllm_bench/run_server.sh
```

验收至少记录：

```text
acceptance rate / mean accepted length
draft latency、target verification latency
TTFT、ITL/TPOT、output tok/s、p95
GPU memory、KV capacity、失败率
相同 seed/sampling 参数下的输出分布或质量集
```

比较 baseline/speculative 时固定 target model revision、GPU、TP/PP、dtype/quantization、input/output length、并发、sampling 和 warm-up。先测 batch=1/低并发 latency，再测接近生产并发的吞吐；只报告 acceptance rate 不能证明端到端加速。

## 6. 参考资料

- [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode/)
