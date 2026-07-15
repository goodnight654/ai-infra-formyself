# G08 / E11 Speculative Decoding 验收报告

日期：2026-07-16

正式运行 commit：`42368a39bcdfd1aff6bee36399ac3173d76c776c`

## 结论

G08 已完成。正式矩阵使用 Qwen2.5-0.5B-Instruct 作为 draft、Qwen2.5-1.5B-Instruct 作为
target，比较普通 decode 与 1/3/5 个 speculative tokens，并分别测试并发 1 和 16。每个单元
重复 3 次，共完成 24 个 benchmark 单元、480 个计量请求和 96 个 warmup 请求，失败请求为 0。

当前组合没有获得加速。并发 1 时，Spec1 与 baseline 基本持平（-0.73%），Spec3/Spec5 分别
下降 21.53%/36.13%；并发 16 时三者分别下降 13.09%/38.88%/54.76%。这不是验收失败：
`RL_VLLM.md` 明确指出 speculative decoding 更适合中低 QPS、内存带宽受限场景，不应假定所有
负载都会提升。本轮 target 只有 1.5B，普通 decode 已很便宜；额外运行 0.5B draft、验证候选并
维护 speculative 状态的成本大于被跳过的 target decode 成本。

质量门槛通过。16 个有标准答案的中英双语算术、逻辑、常识和代码题中，baseline 与所有
speculative variant 均答对 13 题，准确率 81.25%，严格单字母格式率 100%；三种 speculative
方案与 baseline 的 16 个答案完全一致。该结果证明本轮没有测得质量下降，但不代表 1.5B 模型
拥有高任务能力。

## 正式实验设计

| 变量 | 设置 |
| --- | --- |
| Target | Qwen2.5-1.5B-Instruct，revision `989aa798…71aa306` |
| Draft | Qwen2.5-0.5B-Instruct，revision `7ae55760…ef9a775` |
| 普通 decode | 不配置 speculative decoding |
| Speculative decode | `draft_model`，tokens=1/3/5 |
| 输入/输出 | 128 / 128 tokens |
| 并发 | 1、16 |
| 每轮请求 | 并发 1 为 8；并发 16 为 32 |
| 重复 | 每个单元 3 轮 |
| Warmup | 每轮 4 个，不计入接受率和性能窗口 |
| Sampling | temperature=0、min=max tokens、ignore EOS |
| Prefix Cache | 关闭，避免缓存命中成为额外变量 |
| Compile/Graph | 全部 `enforce_eager=true` |
| Model Runner | 全部固定 `VLLM_USE_V2_MODEL_RUNNER=0`，实际日志解析为 V1 |

target 与 draft 的 config、tokenizer 和 safetensors 文件大小/SHA-256 均记录在正式 artifact。
vLLM 版本为 0.25.1；接受率实现与官方 benchmark source path/SHA-256 也写入 provenance。

## 为什么显式固定 V1 Model Runner

第一次完整矩阵中，baseline 自动使用 V2 Model Runner，而安装的 vLLM 0.25.1 不支持在 V2
上使用 `draft_model`，三种 speculative variant 自动回退 V1。这样同时改变了“是否
speculative”和“model runner”，属于混杂实验，不能作为正式结论。

第一次矩阵的 24 个单元和 480 个请求没有丢弃，保存在：

- `artifacts/g08_model_runner_confounded_failure.json`；
- `artifacts/g08_model_runner_confounded_failure_analysis.json`；
- `benchmarks/raw/g08_failures/model_runner_confounded/`。

正式配置增加 `use_v2_model_runner: false`。聚合器不只检查 YAML，还从每个 engine log 判断
实际 runner；任一 variant 不是 V1，正式结果都会 `pass=false`。

## 接受率定义

vLLM 暴露累计 Prometheus counter：

```text
vllm:spec_decode_num_drafts_total
vllm:spec_decode_num_draft_tokens_total
vllm:spec_decode_num_accepted_tokens_total
vllm:spec_decode_num_accepted_tokens_per_pos_total
```

KVForge 在 warmup 结束后读取一次、计量请求结束后再读取一次，以 counter 差值计算：

```text
acceptance_rate   = accepted_tokens / draft_tokens
acceptance_length = 1 + accepted_tokens / drafts
```

其中 `1` 是每轮至少由 target 产生/确认的 token。position 0/1/... 的接受率也单独保存，避免
总接受率掩盖后部候选快速失效的问题。baseline 不应出现这些 counter；任何 speculative 单元
缺失 counter、draft/accepted 计数不为正都会失败。

## 正式性能结果

### 并发 1

| Variant | Output tok/s 均值 ± σ | 相对 baseline | p95 TTFT ms | p95 ITL ms | 接受率 | 接受长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 159.61 ± 0.36 | — | 14.71 | 6.24 | — | — |
| Spec1 | 158.44 ± 5.52 | -0.73% | 14.82 | 6.89 | 72.20% | 1.722 |
| Spec3 | 125.25 ± 0.22 | -21.53% | 23.41 | 9.82 | 54.24% | 2.627 |
| Spec5 | 101.95 ± 3.40 | -36.13% | 32.23 | 12.95 | 41.32% | 3.066 |

Spec1 接受率最高，但每轮只提出一个 token，平均每轮推进 1.722 tokens；额外 draft 开销几乎
抵消收益。Spec3/Spec5 虽然接受长度更大，总候选接受率随 token 数增长而下降，并带来更高 ITL。

### 并发 16

| Variant | Output tok/s 均值 ± σ | 相对 baseline | p95 TTFT ms | p95 ITL ms | 接受率 | 接受长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2337.20 ± 16.41 | — | 31.50 | 6.76 | — | — |
| Spec1 | 2031.27 ± 25.01 | -13.09% | 40.99 | 8.01 | 78.30% | 1.783 |
| Spec3 | 1428.39 ± 37.40 | -38.88% | 59.10 | 11.65 | 62.28% | 2.868 |
| Spec5 | 1057.27 ± 2.23 | -54.76% | 74.42 | 15.23 | 53.13% | 3.657 |

高并发时接受率反而略高，但普通 continuous batching 已能充分利用 target GPU；draft 和验证
路径降低了总吞吐。因此“接受率更高”不等于“服务更快”，必须同时看 throughput、TTFT、ITL。

## 质量门槛与长序列诊断

质量套件包含 16 个固定选择题，要求只输出 A/B/C/D。正式结果：

| Variant | 标准答案准确率 | 严格格式率 | 与 baseline 答案一致率 |
| --- | ---: | ---: | ---: |
| Baseline | 13/16 = 81.25% | 100% | — |
| Spec1 | 13/16 = 81.25% | 100% | 100% |
| Spec3 | 13/16 = 81.25% | 100% | 100% |
| Spec5 | 13/16 = 81.25% | 100% | 100% |

门槛为准确率/格式率至少 75%，且 speculative 不得低于 baseline。75% 是基本 sanity floor，
不是宣称 target 模型达到高水平；本实验的核心问题是 speculative 是否造成回归。

128-token 合成长生成仍保留全文 exact-match 诊断。Spec1/Spec3/Spec5 与 baseline 的 exact-match
并不高，因为自回归生成中一个 token 的差异会改变全部后缀；它不再被误用为唯一质量判据。
所有请求都精确生成 128 tokens，逐请求全文和 SHA 可由 JSONL 复核。

## 显存与启动

| Variant | 健康就绪时间 s | 生命周期峰值 GiB |
| --- | ---: | ---: |
| Baseline | 13.09 | 15.63 |
| Spec1 | 13.56 | 15.60 |
| Spec3 | 13.57 | 15.60 |
| Spec5 | 14.06 | 15.69 |

NVML 峰值受到 `gpu_memory_utilization=0.15` 下 KV cache 预分配影响，不能将表中很小的差值直接
解释为 draft 权重大小。engine log 另行记录 target/draft 权重加载与可用 KV cache。

## 复现与验收

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python scripts/run_g08_speculative_matrix.py

jq -e '
  .pass == true and
  .matrix_complete == true and
  .actual_run_count == 24 and
  (.validation_failures | length) == 0
' artifacts/g08_speculative_decoding_matrix.json
```

正式 runner 拒绝覆盖已有 raw/output。做新实验时必须同时指定新的：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g08_speculative_matrix.py \
  --raw-root benchmarks/raw/g08_experiment_02 \
  --output artifacts/g08_experiment_02.json \
  --processed-output benchmarks/processed/g08_experiment_02.json
```

## 验收边界

G08 通过的范围是当前 GPU、vLLM 0.25.1、BF16 Qwen 0.5B→1.5B、128→128、并发 1/16。
它证明参数透传、实际 draft/target 加载、接受率采集、低/高并发消融和质量回归门槛都可用；
它同时证明该小模型组合不值得在当前负载启用 speculative decoding。不能外推到 7B/70B
target、EAGLE/Medusa、长 decode、不同 interconnect 或其他 vLLM 版本。
