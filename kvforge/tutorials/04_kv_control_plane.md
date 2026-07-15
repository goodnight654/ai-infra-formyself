# 教程 04：从零理解并复现 KV Control Plane

本章不假设你学过缓存、负载均衡或强化学习。完成后，你会知道 KV Cache 为什么能
加速 LLM、为什么多副本会降低命中、模型权重更新为什么必须切换 cache salt，以及
如何用本项目的真实指标验证这些机制。

## 1. 先建立直觉：LLM 为什么需要 KV Cache

LLM 每生成一个新 token，都要让新 token 关注此前所有 token。Attention 中此前
token 的 Key 和 Value 不会因为生成了下一个 token 而改变，所以可以把它们保存在
GPU 中。这个保存区就是 KV Cache。

如果没有 KV Cache，生成第 100 个 token 时还要重新计算前 99 个 token；有缓存后，
只需计算新 token 并读取已有 KV。缓存占用大致为：

```text
bytes_per_token = 2 × layers × KV_heads × head_dim × dtype_bytes
```

开头的 2 分别代表 Key 和 Value。本项目的 Qwen2.5-0.5B 是 24 层、2 个 KV Heads、
head_dim=64、BF16 每元素 2 bytes，因此：

```text
2 × 24 × 2 × 64 × 2 = 12,288 bytes/token
```

运行预算单元测试：

```bash
cd /home/wenlong/llmads/infra-formyself
python -m pytest kvforge/tests/unit/test_kv_budget.py -q
```

`KVBudgetEstimator` 还会解析 vLLM 启动日志中的 Available KV memory 和 token
capacity，用实测 profile 校准理论公式。不要把公式算出的并发直接当成服务配置：
实际还受激活、workspace、调度开销、SLO 和 `max_num_seqs` 限制。

## 2. Prefix Cache 与普通请求内 KV Cache 的区别

请求内 KV Cache 只服务当前生成过程。Prefix Cache 则允许后来的请求复用之前请求
计算过的完整 token blocks。例如 100 个用户都使用同一段 1,792-token system prompt，
除第一次外，其余请求可以跳过大部分 Prefill。

vLLM 按完整 block 做哈希，所以“句子含义类似”不够，token 序列必须完全一致。
因此 M2 workload 明确生成：

```text
[1,792 个组内相同 token] + [256 个请求唯一 token]
```

相关实现位于：

- `kvforge/benchmark/workloads.py`：确定性 Prompt；
- `configs/serve/qwen_dp2_m2_*.yaml`：公共前缀长度、组数和请求规模。

## 3. 为什么 Round-Robin 会浪费 Prefix Cache

两个 vLLM Replica 各有独立 GPU KV Cache。Round-Robin 把同一前缀依次发到 GPU 0、
GPU 1，于是同一前缀要在两张卡上各冷启动一次。Prefix-Affinity 先计算：

```text
route_key = SHA256(policy_version, weight_hash, stable_prefix_tokens)
```

第一次请求选择一个副本并记录 owner；后续相同 key 优先回到 owner。它仍会扣除队列、
KV 水位和请求成本罚分，避免只看缓存而完全忽略拥塞。

三个策略：

- `round_robin`：依次轮转，最简单；
- `least_queue`：选当前在途请求最少的副本；
- `prefix_affinity`：综合前缀局部性与负载分数。

查看路由单元测试：

```bash
python -m pytest kvforge/tests/unit/test_prefix_router.py -q
```

## 4. 为什么 RL 更新权重后不能复用旧 KV

KV 是模型权重对输入计算出的中间结果。假设 Policy 0 的权重产生 KV0，优化器更新后
得到 Policy 1；即使输入 token 完全一样，Policy 1 的正确中间结果也应是 KV1。
把 KV0 交给 Policy 1 会悄悄混合两个模型状态，结果可能能运行但数值已经错误。

KVForge 每次 Policy 更新都会：

1. 增加 `policy_version`；
2. 保存新的 `weight_hash` 与 `last_sync_step`；
3. 生成新的 `cache_salt`；
4. 清除代理的 prefix owner 表；
5. 生产更新默认显式 reset 两个 vLLM 后端。

vLLM 会把 `cache_salt` 加入 Prefix Cache 哈希。即便暂时不 reset，新旧版本也不能
互相命中。状态以原子替换方式写到 `artifacts/m2_policy_*.json`，进程重启不会丢失。

## 5. 启动一个 Prefix-Affinity 服务

终端 A：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/kvforge serve \
  --config configs/serve/qwen_dp2_m2_prefix_affinity.yaml
```

终端 B 检查控制面：

```bash
curl --noproxy '*' http://127.0.0.1:8200/kvforge/status | python -m json.tool
curl --noproxy '*' http://127.0.0.1:8200/metrics | grep kvforge_
```

不要把这个配置监听到公网。`VLLM_SERVER_DEV_MODE=1` 会开放 reset/sleep 等管理端点，
本项目只把它绑定到 localhost。

停止终端 A 使用 `Ctrl-C`。KVForge 会先停代理，再终止两个 vLLM 进程。

## 6. 一条命令复现正式实验

确认两张 GPU 没有其他计算进程后：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m2_kv_control.py
```

脚本会依次：

1. 删除本实验生成的旧 policy state 与 route log；
2. 启动两个 vLLM 后端和一个 KVForge proxy；
3. 抓取实验前 Prometheus counter；
4. 发送 48 个共享前缀请求；
5. 保存请求 JSONL/Parquet、NVML、路由决定和指标差值；
6. 对 Prefix-Affinity 执行 cache-salt 隔离与 reset 验证；
7. 无论成功或异常都终止服务；
8. 写出合并 JSON/Parquet。

重新画图：

```bash
python scripts/render_m2_report.py
```

关键产物：

- `benchmarks/processed/m2_kv_control_summary.json`：机器可读总结果；
- `benchmarks/raw/m2/*/*-requests.jsonl`：每个请求；
- `benchmarks/raw/m2/*/routing_decisions.jsonl`：每次路由完整打分；
- `artifacts/m2_policy_isolation.json`：版本隔离断言；
- `reports/m2_kv_control_plane_report.md`：阶段报告。

## 7. 怎样自己核对，避免只相信报告

```bash
cd /home/wenlong/llmads/infra-formyself
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path('kvforge/benchmarks/processed/m2_kv_control_summary.json').read_text())
for result in d['results']:
    print(
        result['router_policy'],
        result['benchmark']['failed_requests'],
        result['backend_metric_delta']['prefix_hit_rate'],
        result['routing']['route_keys_split_across_replicas'],
    )
print(d['policy_isolation']['salt_isolation_pass'])
print(d['policy_isolation']['reset_pass'])
PY
```

预期三个 failed_requests 都是 0，Prefix-Affinity 的 split 是 0，最后两个布尔值均为
`True`。如果数字不同，先看对应 `supervisor.log` 和 `routing_decisions.jsonl`，不要直接
删除失败证据。

## 8. 常见误区

- 代理 owner hit 不是 vLLM cache hit：前者只说明路由选到同一副本，后者才说明 GPU
  真的复用了 tokens。本项目同时记录两者。
- 高命中不一定更快：单个热门前缀可能把一张 GPU 压满，所以还要看队列、TTFT 和
  两副本分布。
- 更新 route key 但不更新 cache salt 不够：代理隔离与 vLLM 内部隔离必须同时做。
- Reset 成功不代表权重同步成功：真实权重更新、输出变化和回滚属于 M4。
- 一次运行不是统计结论：M5 会固定顺序或随机化顺序并做多次重复、置信区间与消融。
