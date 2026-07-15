# 第 14 章：vLLM CUDA Graph、编译缓存与 O0/O2/O3

本章从零解释为什么同一个模型可以有不同的启动时间和 decode 吞吐，以及怎样公平比较
`enforce_eager`、default CUDA Graph、O0、O2 和 O3。

对应验收项：G07。正式报告是 `reports/g07_vllm_optimization_report.md`。

## 1. 学习目标

完成本章后，你应该能够：

1. 区分 PyTorch eager、`torch.compile` 和 CUDA Graph；
2. 理解 vLLM optimization level 是一组配置，不只是一个“速度档位”；
3. 从 engine log 验证实际 compilation/CUDA Graph mode；
4. 区分空编译缓存首次启动和缓存后的进程冷启动；
5. 正确测量无预热首请求与 warmup 后稳态吞吐；
6. 防止 default/O2/O3 共用缓存污染启动时间；
7. 从 artifact 判断矩阵完整性、均值、标准差和适用边界。

## 2. 三个容易混淆的概念

### 2.1 Eager execution

Eager 模式下，Python 每次调用模型时按当前控制流依次发起算子。它的优点是启动直接、调试
简单；缺点是每个 decode step 有大量重复的 Python、dispatcher 和 kernel launch 开销。

在 vLLM 中：

```yaml
enforce_eager: true
```

会明确关闭模型 `torch.compile` 和 CUDA Graph。engine log 会出现类似：

```text
Enforce eager set, disabling torch.compile and CUDAGraphs
```

### 2.2 `torch.compile`

`torch.compile` 会观察模型计算，将多个操作 lower/优化成更适合当前设备的执行图或 kernel。
第一次编译会花时间，产物可写入 cache；相同代码、shape 范围和环境再次启动时可直接加载。

因此“启动时间”至少有两种：

- first-use：对应缓存为空，需要生成编译产物；
- warm-cache process restart：新进程启动，但复用磁盘编译产物。

这两者都是真实场景，必须分开报告。

### 2.3 CUDA Graph

CUDA Graph 会捕获一串 GPU 操作及依赖，后续用一次 graph launch 重放，减少 CPU 发起许多小
kernel 的开销。自回归 decode 每一步形状相近、操作重复，因此常能获益。

CUDA Graph 并不等于 `torch.compile`：一个负责降低/优化计算，一个负责捕获和重放执行序列；
vLLM optimization level 可以同时组合两者。

## 3. vLLM 0.25.1 的 optimization level

本项目不根据记忆猜 O0/O2/O3，而是从实际运行 venv 读取源码映射：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
from vllm.config.vllm import (
    OPTIMIZATION_LEVEL_TO_CONFIG,
    OptimizationLevel,
    VllmConfig,
)
print("default", int(VllmConfig.optimization_level))
for level in OptimizationLevel:
    config = OPTIMIZATION_LEVEL_TO_CONFIG[level]
    print(level.name, config["compilation_config"]["cudagraph_mode"])
print(
    "O2 equals O3",
    OPTIMIZATION_LEVEL_TO_CONFIG[OptimizationLevel.O2]
    == OPTIMIZATION_LEVEL_TO_CONFIG[OptimizationLevel.O3],
)
PY
```

当前输出的核心信息：

```text
default 2
O0 NONE
O1 PIECEWISE
O2 FULL_AND_PIECEWISE
O3 FULL_AND_PIECEWISE
O2 equals O3 True
```

所以当前版本的“default graph”和显式 O2 应解析成相同优化配置；O3 也与 O2 相等。未来版本
可能改变，重新实验时必须重新采集 provenance。

## 4. 五套配置分别是什么

列出配置：

```bash
ls configs/serve/qwen_g07_*.yaml
```

### 4.1 Eager

`configs/serve/qwen_g07_eager.yaml`：

```yaml
enforce_eager: true
```

不显式传 optimization level。虽然 vLLM 默认 level 是 O2，`enforce_eager` 会在最终运行时把
compile 和 graph 关闭。因此必须看 engine log 的 effective config，而不是只看 default 值。

### 4.2 Default Graph

`configs/serve/qwen_g07_default_graph.yaml`：

```yaml
enforce_eager: false
```

不写 `optimization_level`，让当前 vLLM 默认值生效。这是“用户直接使用默认 graph 行为”的
真实路径。

### 4.3 O0、O2、O3

三份配置显式加入：

```yaml
optimization_level: 0  # 或 2、3
```

KVForge 将它转为 vLLM CLI：

```text
--optimization-level 0
```

如果 YAML 写 4 或负数，config validator 会在启动进程前拒绝。

## 5. 为什么不能让五种模式共用全局 cache

假设执行顺序是 default→O2→O3，并且三者都使用 `~/.cache/vllm`：

```text
default round 1: 编译并写入 cache
O2 round 1:      直接命中 default 的 cache
O3 round 1:      再次命中同一 cache
```

此时 O2/O3 的“round 1”不是首次编译，启动时间对比不公平。G07 的第一次诊断矩阵确实复现了
这个问题：default 第一轮约 27.1 秒，O2/O3 第一轮却只有约 14.6/15.1 秒，日志明确显示它们
`Directly load` default 建立的同一 cache。

正式 runner 为每个 variant 设置独立路径：

```text
benchmarks/raw/g07/cache/eager
benchmarks/raw/g07/cache/default_graph
benchmarks/raw/g07/cache/o0
benchmarks/raw/g07/cache/o2
benchmarks/raw/g07/cache/o3
```

规则是：

1. round 1 从空的本 variant cache 开始；
2. round 2/3 保留本 variant round 1 产物；
3. variant 之间永不共享；
4. 不删除或修改用户的 `~/.cache/vllm`。

## 6. 正式测量的生命周期

每个 variant 每轮执行：

```text
启动生命周期 NVML 采样
  -> spawn KVForge supervisor
  -> supervisor spawn vLLM
  -> 等 /health
  -> 记录 startup_health_s
  -> 发 1 个 warmup=0 首请求
  -> 发 4 个 warmup 请求
  -> 发 16 个 concurrency=8 稳态请求
  -> 终止 supervisor/vLLM
  -> 停止 NVML
  -> 复制并解析 engine log
  -> 写 round.json
```

为什么把 first request 和 steady 分开？因为服务健康不等于所有 shape、kernel、graph 都已经在
真实请求上使用过。用户第一次调用关心首请求；长期服务更关心预热后的稳态。

## 7. 运行正式矩阵

先确认没有残留服务：

```bash
ss -ltnp | rg ':8271\b' || true
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

进入项目并运行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python scripts/run_g07_optimization_matrix.py --rounds 3
```

命令会运行 15 个 vLLM 进程，耗时数分钟。每轮输出类似：

```text
G07 o2 round 1/3
  status=ok startup=31.07 matrix_pass=False
```

前 14 轮 `matrix_pass=False` 是正确行为，因为矩阵还不完整。只有最后一条 record 写入且所有
模式校验通过后才允许 `matrix_pass=True`。

### 7.1 中断后续跑

runner 每轮都会增量写 artifact。若同一 commit 上意外中断：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g07_optimization_matrix.py \
  --rounds 3 --resume
```

`--resume` 只跳过 `status=ok` 的 variant/round。若 artifact 的 implementation commit 与当前
HEAD 不同，runner 会拒绝续跑，防止新旧代码混成一份正式结果。

### 7.2 做新的实验，而不是覆盖正式结果

正式输出存在时，不带 `--resume` 会拒绝覆盖。新实验应指定三个新位置：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g07_optimization_matrix.py \
  --rounds 3 \
  --raw-root benchmarks/raw/g07_experiment_02 \
  --output artifacts/g07_experiment_02.json \
  --processed-output benchmarks/processed/g07_experiment_02.json
```

## 8. 首先检查“矩阵真的完整”

```bash
jq '{pass, matrix_complete, expected_record_count,
     record_count: (.records | length), validation_failures}' \
  artifacts/g07_vllm_optimization_matrix.json
```

正式结果：

```json
{
  "pass": true,
  "matrix_complete": true,
  "expected_record_count": 15,
  "record_count": 15,
  "validation_failures": []
}
```

如果只有 5 个 variant 各一轮，而 `pass` 却为 true，属于聚合器 bug。当前 runner 额外检查
record 总数与每 variant 的 requested rounds，避免部分矩阵提前通过。

## 9. 检查 effective runtime config

查看 O2 第一轮解析结果：

```bash
jq '.records[]
  | select(.variant == "o2" and .round == 1)
  | .engine_resolution' \
  artifacts/g07_vllm_optimization_matrix.json
```

预期核心字段：

```json
{
  "config_line_found": true,
  "enforce_eager": false,
  "compilation_mode": "VLLM_COMPILE",
  "cudagraph_mode": "FULL_AND_PIECEWISE",
  "compile_cache_status": "built"
}
```

再检查五个 variant：

```bash
jq '.variants
  | with_entries(.value |= {
      resolved_enforce_eager,
      resolved_compilation_modes,
      resolved_cudagraph_modes,
      compile_cache_status_by_round
    })' artifacts/g07_vllm_optimization_matrix.json
```

default/O2/O3 必须是 round 1 `built`、round 2/3 `hit`；eager/O0 必须全部 `not_used`。

## 10. 读启动时间

```bash
jq '.variants
  | with_entries(.value |= {
      first_startup_s,
      warm_cache_startup_s,
      startup_health_s
    })' artifacts/g07_vllm_optimization_matrix.json
```

`first_startup_s` 是空 variant cache；`warm_cache_startup_s` 只聚合 round 2/3；
`startup_health_s` 把三轮一起给出均值/标准差/min/max。

不要只引用三轮总均值。例如 O2 三轮均值约 20.4 秒，但它混合了一次 31.1 秒首次编译与两次
15.1 秒缓存后启动。对用户的实际部署问题，分开两个数更有意义。

## 11. 读首请求和稳态结果

```bash
jq '.variants
  | with_entries(.value |= {
      first_request_e2e_ms,
      first_request_ttft_ms,
      steady_output_tokens_per_s,
      steady_p95_ttft_ms,
      steady_p95_itl_ms
    })' artifacts/g07_vllm_optimization_matrix.json
```

当前正式结果大致分成两组：

```text
eager/O0:
  first E2E 371-386 ms
  steady output 1.36-1.38k token/s

default/O2/O3:
  first E2E 104-105 ms
  steady output 4.30-4.43k token/s
```

O3 的标准差约 200 token/s，远高于 default 的约 9.7 token/s。既然当前源码 O2/O3 配置相等，
不能看到 O3 某轮最快就说 O3 有额外优化；应把差异归入短矩阵的运行波动。

## 12. 读显存时不要误解

生命周期 NVML 从服务启动前采样到退出后，包含权重、KV allocation、编译/capture 和其他运行
缓冲。查询：

```bash
jq '.records[]
  | {variant, round,
     baseline: .lifecycle_nvml.baseline_memory_bytes,
     peak: .lifecycle_nvml.peak_memory_bytes,
     increment: .lifecycle_nvml.peak_increment_from_baseline_bytes}' \
  artifacts/g07_vllm_optimization_matrix.json
```

vLLM 又会按 `gpu_memory_utilization` 调整 KV cache，所以不同 variant 的总 peak 接近，不代表
CUDA Graph 完全没有内存。engine log 还报告 graph capture 约 0.11 GiB。这两个口径回答不同
问题：NVML 是服务总峰值，log 是 graph capture 自身估计。

## 13. 原始证据在哪里

一个 round 目录包含：

```text
benchmarks/raw/g07/o2/round-01/
├── engine.log
├── supervisor.log
├── lifecycle-nvml.jsonl
├── round.json
├── first_request/
│   ├── *-requests.jsonl
│   ├── *-requests.parquet
│   ├── *-nvml.jsonl
│   └── *-summary.json
└── steady/
    └── 同样四类文件
```

验证请求总数：

```bash
find benchmarks/raw/g07 -path '*/steady/*-requests.jsonl' -type f -print0 \
  | xargs -0 wc -l
```

15 个 steady JSONL 合计应为 240 行；15 个 first JSONL 合计 15 行。

隔离 compile cache 可能包含大体积二进制，只用于本机运行。正式验证后不提交这些 cache；cache
build/hit 事实已由 engine log、状态字段和 log SHA-256 固化。

## 14. 常见失败

### 14.1 O2 第一轮显示 `hit`

说明 cache root 不为空，或它与其他 variant 共享。不要继续算正式启动均值。换新的 raw root，
确认每 variant 独立，然后重新运行。历史诊断见
`artifacts/g07_shared_compile_cache_contamination.json`。

### 14.2 `NameError: raw_root is not defined`

隔离 runner 初版把 cache block 放进 provenance helper，变量不在作用域内。当前 cache root 只在
`_run_round` 创建并注入 supervisor 环境。历史失败发生在 GPU 启动前，见
`artifacts/g07_isolated_cache_runner_nameerror.json`。

### 14.3 服务健康等待超时

先看当前 round 的 `supervisor.log` 和配置 `log_dir` 下 engine log，再检查端口/GPU：

```bash
ss -ltnp | rg ':8271\b'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

只终止本轮 supervisor 的进程组。不要使用全局 `pkill vllm`，因为同机可能有别的任务。

### 14.4 有 15 条 record 但 effective config 缺失

如果 engine log 格式变化，解析器可能找不到 `Initializing a V1 LLM engine`。此时请求成功也不能
证明 optimization level 生效。更新 parser、增加对应版本测试，再重新生成正式 artifact。

### 14.5 O3 比 O2 慢

先看 runtime provenance 的 `o2_o3_config_equal`。当前版本为 true，差异主要是噪声、GPU 时钟、
温度或短样本。不要强行找“更高级却更慢”的算法解释。若未来版本配置不等，再扩大 rounds 和
workload 后讨论。

## 15. 实验记录模板

```text
日期：
git commit：
GPU/driver：
vLLM 版本：
vLLM source SHA-256：
默认 optimization level：
O2/O3 config 是否相等：

模型/dtype/max length：
input/output：
concurrency/requests：
warmup：
prefix cache：
VLLM_CACHE_ROOT 隔离策略：

每 variant effective compilation mode：
每 variant effective cudagraph mode：
round 1 cache build 是否通过：
round 2/3 cache hit 是否通过：

空缓存首次启动：
缓存后启动均值/标准差：
无预热首请求 E2E/TTFT：
稳态 output token/s 均值/标准差：
p95 TTFT/ITL：
生命周期显存峰值：

失败请求：
被拒绝的诊断轮次：
不能外推的边界：
artifact/raw log：
```

## 16. 自测题

1. 为什么“每轮都新建进程”仍不等于“每轮都空编译缓存”？
2. default/O2/O3 共用 cache 会怎样污染首次启动比较？
3. 为什么 engine log 比 YAML 更能证明 CUDA Graph 实际启用？
4. 当前版本 O2/O3 配置相等时，能否根据三轮均值给 O3 排名？
5. 为什么 NVML 总峰值不能直接当作 CUDA Graph 自身显存？
6. 为什么 runner 在前 14 条 record 时必须保持 `pass=false`？

最后，只看 `artifacts/g07_vllm_optimization_matrix.json`，找出五个 variant 的空缓存启动、缓存后
启动、首请求 E2E、稳态吞吐、graph mode 和 cache status。能解释这些字段之间的因果关系，才
算真正掌握本章。
