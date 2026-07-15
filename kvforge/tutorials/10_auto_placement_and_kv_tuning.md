# 第 10 章：自动选择 GPU 放置并调优 KV Cache

这一章从零解释两个经常被混淆的问题：模型应该用一张卡、两份副本还是两卡切分；确定
放置后，vLLM 的 KV Cache 与 scheduler 参数应该怎样搜索。完成后，你可以复现 G01/G02，
读懂每个候选为什么通过或被拒绝，并设计自己的搜索实验。

## 1. 本章目标

你将学会：

1. 区分 Single、Data Parallel（DP）和 Tensor Parallel（TP）；
2. 用真实硬件与模型 manifest 自动推荐放置；
3. 理解显存预算里模型权重、KV Cache 和运行时 workspace 的作用；
4. 运行 `KVAutoTuner`，逐候选启动 vLLM、warmup、压测和清理；
5. 用延迟 SLO、错误数和 OOM 约束筛选候选；
6. 从原始 JSONL、服务日志和 summary 追溯最终选择。

## 2. 前置条件

默认从项目目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

先确认两个 manifest 存在：

```bash
test -f artifacts/hardware_manifest.json
test -f artifacts/model_manifest.json
```

如果第一条失败，运行硬件采集：

```bash
kvforge hardware profile \
  --output-dir artifacts \
  --extra-python ../.venv-vllm/bin/python
```

如果第二条失败，先在 Hugging Face cache 中找到真实 snapshot，再运行：

```bash
kvforge model inspect \
  --model-path ../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/REPLACE_ME \
  --output artifacts/model_manifest.json
```

`REPLACE_ME` 不能原样复制。它必须替换为本机 snapshot 目录名。

## 3. 先理解 Single、DP 与 TP

可以把模型想成一本很厚的参考书，两张 GPU 是两张桌子。

- **Single**：一本书放在一张桌上，一个服务使用一张 GPU。最简单，也没有跨卡逐层通信。
- **DP**：两张桌子各放一本完整副本。两个服务可以并行接待不同请求，但每张卡都必须放得下
  完整模型。
- **TP**：一本书拆成两半，每张桌子放一半。每一层计算都要在两卡之间交换结果，适合单卡
  放不下的模型，但 PCIe 通信可能增加延迟。

所以“有两张卡就一定 TP2”是错误的。小模型追求吞吐时，DP2 往往比 TP2 更自然；低并发
追求延迟时，Single 可以避免不必要的资源与通信；只有单卡容量不足时，TP 才是必要条件。

## 4. 自动 Placement 使用哪些输入

推荐器读取以下真实数据：

- GPU 数量与每卡显存：来自 `hardware_manifest.json`；
- PCIe/NVLink 等拓扑：来自硬件 manifest；
- 模型权重字节数与每 token KV 字节数：来自 `model_manifest.json`；
- 输入长度、输出长度和并发：来自服务配置；
- `latency`、`throughput` 或 `capacity` 目标：来自服务配置。

当前保守估算为：

```text
required_kv_tokens = (input_tokens + output_tokens) × concurrency
kv_bytes           = required_kv_tokens × kv_bytes_per_token
single_bytes       = model_weight_bytes × 1.15 + kv_bytes
tp_bytes_per_gpu   = ceil((model_weight_bytes + kv_bytes) / gpu_count) + 2 GiB
available_bytes    = per_gpu_memory_bytes × gpu_memory_utilization
```

`1.15` 给模型加载与运行时对象留余量，TP 的额外 2 GiB 是 workspace 余量。这是决策预算，
不是 vLLM 最终精确显存占用；真正上线仍要用 NVML 和引擎日志验证。

## 5. 运行一次自动推荐

查看命令帮助：

```bash
kvforge placement recommend --help
```

对自动配置执行推荐：

```bash
kvforge placement recommend \
  --config configs/serve/qwen_auto.yaml \
  --hardware-manifest artifacts/hardware_manifest.json \
  --model-manifest artifacts/model_manifest.json \
  --output artifacts/my_auto_placement.json
```

检查输出：

```bash
jq '{mode, replicas, tensor_parallel_size, reason, candidate_memory}' \
  artifacts/my_auto_placement.json
```

成功时应看到 `mode` 为 `single`、`dp` 或 `tp`，并且每个候选都有 `fits`、每卡需求和每卡
可用显存。不要只抄最终模式；`reason` 和候选容量才是审计决策的依据。

配置中的关键字段类似：

```yaml
parallel_mode: auto
placement_objective: throughput
placement_input_tokens: 128
placement_output_tokens: 64
placement_concurrency: 32
gpu_memory_utilization: 0.25
```

若将目标改为 `latency` 且并发改为 1，小模型通常推荐 Single；吞吐目标和足够并发下，
两张卡都能装完整副本时通常推荐 DP2。

## 6. 复现 G01 三场景矩阵

```bash
python scripts/run_auto_placement_matrix.py
jq '.scenarios[] | {name, scope, mode: .decision.mode, reason: .decision.reason}' \
  artifacts/g01_auto_placement_matrix.json
```

你应看到当前 Qwen2.5-0.5B 的吞吐场景为 DP、延迟场景为 Single；第三个 110 GiB 权重场景
为 TP。第三个场景明确标记 `counterfactual`，只测试容量逻辑，并没有加载真实 110 GiB 模型。
把逻辑覆盖写成真实性能实验会破坏项目的证据规则。

## 7. KVAutoTuner 在调什么

放置解决“用几张 GPU、怎样分”，KV 调参解决“在这个放置上怎样使用显存和 scheduler”。
当前搜索轴包括：

- `gpu_memory_utilization`：vLLM 可使用的 GPU 显存比例；
- `max_num_seqs`：scheduler 同时维护的序列上限；
- `max_num_batched_tokens`：一次 scheduler iteration 的 token budget；
- `block_size`：KV block 的 token 数；
- `kv_cache_dtype`：KV 数据类型；
- Chunked Prefill 与 Prefix Cache 开关。

更大的值不保证更快。更高显存比例可能增加容量，也可能没有改善当前短 workload；更大的 token
budget 可能提高 batch 效率，也可能改变排队和尾延迟。必须以真实请求比较。

## 8. 搜索流程与安全边界

每个候选严格执行：

```text
生成候选 -> 启动独立 vLLM -> 等待健康检查 -> warmup
         -> 保存请求与 NVML -> 聚合指标 -> 停止服务 -> 评估约束
```

无论成功还是失败，清理步骤都会尝试终止服务。候选出现以下任一情况即不可行：

- 服务启动失败或没有 summary；
- 请求错误不为零；
- 日志或记录检测到 OOM；
- p95 TTFT、ITL 或 E2E 超过 SLO。

只在可行候选中按 goodput 选择最高者。这样可以避免“吞吐很好但一部分请求失败”的伪最优。

## 9. 运行 G02 的真实搜索

下面命令会顺序启动八次 vLLM，大约需要几分钟：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_kv_autotuner.py \
  --config configs/serve/qwen_single.yaml \
  --port 8270 \
  --input-len 512 \
  --output-len 128 \
  --concurrency 8 \
  --requests 16 \
  --gpu-memory-utilization 0.20 0.25 \
  --max-num-seqs 64 128 \
  --max-num-batched-tokens 4096 8192 \
  --block-size 16 \
  --kv-cache-dtype auto \
  --chunked-prefill 1 \
  --prefix-caching 1
```

为什么用 `env -u LD_LIBRARY_PATH`：当前主机的 ADS/系统环境可能污染动态库搜索路径；vLLM
使用隔离环境自己的 CUDA/Python 依赖更可靠。为什么只有八个候选：先做小而完整的 smoke grid，
确认启动、失败记录、清理和选择逻辑，再扩大搜索空间。

运行期间可在另一终端观察进度：

```bash
wc -l benchmarks/raw/g02_kv_autotuner_candidates.jsonl
nvidia-smi
```

第一条从 1 增长到 8；第二条用于确认当前候选正在占用 GPU。不要并行再启动一组相同端口或
相同 GPU 的实验。

## 10. 读懂结果

查看最终选择：

```bash
jq '.selected | {
  candidate: .candidate,
  feasible,
  rejection_reasons,
  goodput_requests_per_s,
  total_tokens_per_s,
  p95_ttft_ms,
  p95_itl_ms,
  p95_e2e_ms
}' artifacts/g02_kv_autotuner_summary.json
```

2026-07-15 的本机实测选中 `kv-0003`：memory utilization 0.20、`max_num_seqs=128`、
token budget 8,192。它达到 10.931 req/s、6,995.91 tok/s，p95 TTFT/ITL/E2E 分别为
25.29/5.43/708.07 ms，错误和 OOM 均为零。

列出所有候选及拒绝原因：

```bash
jq -c '{id: .candidate.candidate_id, feasible, rejection_reasons,
  goodput_requests_per_s, p95_ttft_ms, p95_itl_ms, p95_e2e_ms}' \
  benchmarks/raw/g02_kv_autotuner_candidates.jsonl
```

本轮八个候选都可行，选择发生在约束内 goodput 排序阶段。若将 TTFT SLO 降到 20 ms，本轮
候选会因 `p95_ttft_ms` 被拒绝；这不是脚本失败，而是没有配置满足业务约束。

## 11. 从结论追到原始请求

审计链是：

```text
g02_kv_autotuner_summary.json
  -> selected.source_artifact
  -> 候选 summary
  -> 同目录 request JSONL / Parquet / NVML JSONL
  -> selected.engine_log
```

先得到选中候选的路径：

```bash
jq -r '.selected.source_artifact, .selected.engine_log' \
  artifacts/g02_kv_autotuner_summary.json
```

请求级 JSONL 可验证每个请求的 TTFT、ITL、E2E、token 数和错误；NVML JSONL 可验证运行时
显存与利用率；engine log 可验证真实启动参数、KV 容量及是否发生 OOM。

## 12. 常见失败与定位

### 12.1 直接运行脚本时报 `No module named kvforge`

确认使用仓库当前版本的 `scripts/run_auto_placement_matrix.py`；它会把项目根目录加入
`sys.path`。也可以先执行 `python -m pip install -e .`。不要通过复制包目录解决，这会制造
两个不一致源码副本。

### 12.2 端口已占用

```bash
ss -ltnp | rg ':8270'
```

若是你自己的旧 vLLM 进程，先按 PID 确认命令再终止；否则给 tuner 换一个空闲端口。不要用
模糊的 `pkill python`，它可能终止训练或其他实验。

### 12.3 所有候选都不可行

依次检查 summary 的 rejection reasons、`servers/` 下的日志、请求错误和 SLO。先放宽一个
约束或缩短 workload 做 smoke；不要删掉失败行再宣称搜索成功。

### 12.4 GPU 仍被占用

```bash
nvidia-smi
ss -ltnp | rg ':8270'
```

如果 tuner 被强制中断，检查 PID 与命令行后清理对应子进程。重新运行前确认端口和 GPU 都
没有残留服务。

## 13. 实验记录模板

每次扩大搜索时至少记录：

```text
日期：
Git commit：
硬件 manifest：
模型 manifest / checkpoint：
放置模式与原因：
输入/输出/并发/请求数：
候选轴：
SLO 与错误/OOM 约束：
warmup 次数与正式重复次数：
选中候选：
均值/方差：
原始 artifact 路径：
失败候选及原因：
不能外推的边界：
```

当前 G02 只是一次短搜索。若用于生产决策，必须按 G19 增加多轮重复、均值/方差，并固定
commit、依赖版本和 container/image provenance。

## 14. 练习与验收

1. 把 `qwen_auto.yaml` 的目标改为 latency、并发改为 1，解释为什么推荐结果变化。
2. 不运行服务，手算并验证 110 GiB 反事实场景为什么 Single 不可放而 TP2 可放。
3. 给 tuner 增加一个 `max_num_seqs=32` 候选，预测候选数，再用 JSONL 行数验证。
4. 将 p95 TTFT SLO 设得比所有现有候选更严格，确认不可行候选仍保留 rejection reason。
5. 从选中 summary 定位一个请求 JSONL，解释 TTFT、ITL、E2E 三者分别描述什么。

你只有在能从最终选择一路追到服务日志和请求级数据，并能明确说出反事实 TP 场景不是真实
大模型 benchmark 时，才算完成本章。
