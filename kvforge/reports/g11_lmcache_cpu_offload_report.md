# G11 / E10 Prefix Cache 与 LMCache CPU Offload 验收报告

日期：2026-07-16

正式实验实现 commit：`8f8fa0be2850ebf9bf3220c91266455aba1f8fff`

## 结论

G11 / E10 已完成实现、真实 GPU/CPU 实测和证据验收。正式矩阵比较：

- vLLM 原生 GPU Prefix Cache；
- 原生 Prefix Cache + LMCache `LocalCPUBackend`。

两种配置各运行 3 次，每次使用全新服务进程。每轮先写入 1 个目标前缀，再写入 20 个互异
前缀，最后回访最早的目标前缀。单个前缀为 7,168 token，回访前工作集为 150,528 token；
vLLM 启动日志实测 GPU KV 容量只有 128,192 token。因此工作集明确超过 GPU 容量 22,336
token，不是“连续请求两次、第二次还留在 GPU”这种弱命中实验。

正式 6 轮全部通过：

- Prefix-only 三轮回访均为 `cached_prompt_tokens=0`，证明最早前缀已被 GPU LRU 逐出；
- LMCache 三轮回访均为 `cached_prompt_tokens=7167/7168`；
- LMCache 的 vLLM external-prefix counter 三轮均命中 7,167 token；
- LMCache engine log 三轮均从 CPU 取回完整 7,168 token；
- 每轮先向 CPU 存储 150,528 token、1.722 GiB；
- CPU store/retrieve 有效带宽均值为 17.10/22.04 GB/s；
- 回访 TTFT 从 36.69 ms 降至 23.33 ms，实测加速 1.57×；
- 回访 E2E 从 70.28 ms 降至 57.93 ms，实测加速 1.21×。

代价同样保留：LMCache 平均冷启动增加 22.88%，整个“写满再回访”工作负载墙钟增加
13.83%，进程树峰值 RSS 比 prefix-only 高约 1.946 GB。它适合用 CPU 容量换取被 GPU 逐出
前缀的复用，不代表每种流量都会降低总成本。

## 正式实验设计

| 项目 | 设置 |
| --- | --- |
| 模型 | Qwen2.5-0.5B-Instruct，revision `7ae55760…ef9a775` |
| 物理设备 | GPU1；单实例 vLLM |
| vLLM | 0.25.1+cu129 |
| LMCache | 0.5.1 |
| Torch / CUDA | 2.11.0+cu129 / CUDA 12.9 |
| 模型 dtype | BF16 |
| 最大上下文 | 8,192 token |
| GPU memory utilization | 0.03 |
| GPU KV 容量 | engine log 实测 128,192 token，约 1.467 GiB |
| 单前缀 | 7,168 token，Qwen KV 约 0.0820 GiB |
| 回访前唯一前缀 | 21 个：目标 1 个 + filler 20 个 |
| 回访前工作集 | 150,528 token，约 1.722 GiB |
| 输出 | 固定 8 token |
| 并发 | 1；严格顺序写入，保证 LRU 压力可解释 |
| 采样 | `temperature=0`、`min_tokens=max_tokens`、`ignore_eos=true` |
| 重复 | 每个 variant 3 次；每轮重新启动服务 |
| LMCache CPU 池 | 2.0 GiB，chunk 256 token，LRU |

正式 artifact：

- `artifacts/g11_lmcache_cpu_offload_matrix.json`；
- `artifacts/g11_environment_lock.json`；
- `benchmarks/processed/g11_lmcache_cpu_offload_matrix.json`；
- `benchmarks/raw/g11/formal/<variant>/repeat-XX/`。

每个 raw repeat 都包含 22 条请求、完整 engine log、递归进程树 RSS 时序与聚合 record。
正式 artifact 与 processed 副本逐字节相同。

## 为什么普通“两次相同请求”不能证明 CPU Offload

若只向服务发送同一个 4K prompt 两次，第二次可能直接命中 vLLM GPU Prefix Cache：

```text
第一次：GPU 计算 prompt KV，同时 LMCache 保存一份
第二次：GPU 上的 KV 仍在，vLLM 直接复用
```

此时即使日志出现 LMCache connector，也不能证明 CPU 中的 KV 对容量有贡献。G11 必须制造
以下时间线：

```text
1. 写入目标前缀 P0
2. 写入 P1 ... P20，工作集超过原生 GPU KV 容量
3. 原生 LRU 逐出最老的 P0
4. 再请求 P0
5. Prefix-only 必须重算；LMCache variant 必须从 CPU 取回
```

为了不让不同 filler 共享第一个 cache block，P0–P20 分别使用不同合法 token ID，且每个前缀
内部重复同一 token。请求顺序、token 数和输出长度在两个 variant 间完全相同。

## KV 容量手算与实测闭环

Qwen2.5-0.5B 使用 24 层、2 个 KV head、head dimension 64、BF16 两字节。每 token 的 KV
理论字节数为：

```text
K + V = 2
layers = 24
kv_heads = 2
head_dim = 64
dtype_bytes = 2

bytes_per_token = 2 × 24 × 2 × 64 × 2 = 12,288 bytes = 12 KiB
```

所以：

```text
GPU KV = 128,192 × 12,288 bytes ≈ 1.467 GiB
单前缀 =   7,168 × 12,288 bytes ≈ 0.0820 GiB
工作集 = 150,528 × 12,288 bytes ≈ 1.7227 GiB
```

LMCache 每轮日志恰好出现 21 次 `Stored 7168`，聚合得到 150,528 token 和 1.722 GiB，与
模型公式、工作负载计数互相吻合。该工作集超过 GPU token 容量约 17.42%，但低于 2.0 GiB
CPU 池，因此“GPU 放不下、CPU 放得下”的实验区间是预先构造的，而不是看到结果后再解释。

## 集成实现

`ServeConfig` 新增两个独立字段：

```yaml
lmcache_config_file: ../lmcache/g11_cpu_offload.yaml
kv_transfer_config:
  kv_connector: LMCacheConnectorV1Dynamic
  kv_role: kv_both
  kv_connector_module_path: lmcache.integration.vllm.lmcache_connector_v1
```

配置加载器要求：

1. `kv_transfer_config` 必须是 mapping；
2. 必须同时有 connector 和 role；
3. role 只能是 `kv_both`、`kv_producer` 或 `kv_consumer`；
4. `lmcache_config_file` 必须存在；
5. 指定 LMCache 文件时 connector 名必须确实为 LMCache。

engine builder 将 transfer config 以 JSON 传给 vLLM 的 `--kv-transfer-config`，并只对子进程设置：

```text
LMCACHE_CONFIG_FILE=<absolute path>
PYTHONHASHSEED=0
```

固定 `PYTHONHASHSEED` 很重要。当前 LMCache/vLLM 组合回退到 Python builtin chunk hash；若
不同进程使用随机 seed，相同 token 可能得到不同 cache key。首次 smoke 日志真实出现该警告；
修复后正式 3 轮日志均不再出现 `Using builtin hash without PYTHONHASHSEED set`。

CPU 配置为：

```yaml
chunk_size: 256
local_cpu: true
max_local_cpu_size: 2.0
save_unfull_chunk: false
enable_async_loading: false
enable_blending: false
use_layerwise: false
```

本轮关闭 async loading、blending 和 layerwise transfer，是为了让 E10 只比较“有没有 CPU
容量层”，减少其他优化变量。它不是对这些能力的否定。

## 容量与命中结果

| 指标 | Prefix-only | LMCache CPU |
| --- | ---: | ---: |
| 通过轮次 | 3/3 | 3/3 |
| 回访 cached prompt | 0 | 7,167 / 7,168 |
| 回访 native GPU prefix hits | 0 | 0 |
| 回访 external queries | 0 | 7,168 |
| 回访 external hits | 0 | 7,167 |
| LMCache store / 轮 | 0 | 150,528 token / 1.722 GiB |
| LMCache retrieve / 轮 | 0 | 7,168 token / 0.0820 GiB |

LMCache 请求日志同时给出：

```text
Total tokens: 7168
Inference Engine computed tokens: 0
LMCache hit tokens: 7168
need to load: 7167
Retrieved 7168 out of 7168 required tokens
```

Prometheus/API 把可复用 prompt 计为 7,167，而 LMCache chunk transport 搬运完整 7,168 token。
一 token 差异来自调度/生成边界的计数语义；报告同时保留两种口径，不把 7,167 改写成
7,168，也不把 transport 数量当成 API cached 数量。

## 延迟、带宽与内存

以下为三轮均值，`±` 为样本标准差：

| 指标 | Prefix-only | LMCache CPU | 变化 |
| --- | ---: | ---: | ---: |
| 回访 TTFT | 36.69 ± 0.51 ms | 23.33 ± 0.83 ms | -36.43%，1.57× |
| 回访 E2E | 70.28 ± 0.48 ms | 57.93 ± 1.57 ms | -17.57%，1.21× |
| 整个 22 请求 workload | 1.605 s | 1.827 s | +13.83% |
| 冷启动到 health | 13.849 s | 17.018 s | +22.88% |
| 递归进程树峰值 RSS | 4.100 GB | 6.045 GB | +1.946 GB |
| CPU store 有效带宽 | 不适用 | 17.10 GB/s | — |
| CPU retrieve 有效带宽 | 不适用 | 22.04 GB/s | — |
| 21 次 store 累计成本 | 0 | 100.68 ms | — |
| 1 次 retrieve 成本 | 0 | 3.72 ms | — |

为什么回访更快而整个 workload 更慢？前 21 个前缀都只访问一次。Prefix-only 计算后无需向
CPU 复制；LMCache 则为未来复用额外 offload，累计约 100.68 ms，并承担 connector 查询和
管理开销。最后一次回访从 CPU 恢复比重新 prefill 快约 13.37 ms，但一次复用尚不足以偿还
此前所有写入成本。

因此正确结论是：LMCache 提供容量扩展，并在本轮被逐出前缀回访上降低延迟；要改善整段流量
的墙钟，需要足够高的复用次数或更合适的准入/异步 offload 策略。

## 环境变化与依赖锁

LMCache 安装在既有 `.venv-vllm`，不是系统 Python。安装后已验证：

- `lmcache==0.5.1`；
- `lmcache.c_ops` 可加载；
- dynamic connector 类可导入；
- vLLM 0.25.1 和 Torch 2.11.0+cu129 仍可启动真实服务；
- `pip check` 返回 `No broken requirements found.`。

安装不仅增加 `lmcache`，还使 NumPy 从 2.4.6 变为 2.2.6、protobuf 从 7.35.1 变为 6.33.6、
OpenTelemetry 1.43 变为 1.40，并增加 CPU/remote backend 相关依赖。完整安装前后 `pip freeze`、
新增/移除集合、SHA-256 和当前源码 hash 均保存在 `artifacts/g11_environment_lock.json`。不能
只在 README 写一句 `pip install lmcache` 后忽略环境漂移。

## 首次正式运行失败审计

第一次 2×3 正式矩阵的缓存功能、带宽和性能结果均完整，但被 RSS gate 拒绝。错误的 monitor
只按外层 supervisor 的 process group 采样；KVForge supervisor 会启动新 session 的 vLLM，
vLLM 又启动 EngineCore，因此错误样本的 `max_process_count=1`，只看到约 30 MB wrapper，遗漏
真正持有模型与 CPU cache 的进程。

失败证据没有覆盖：

- `artifacts/g11_process_group_rss_failure.json`；
- `artifacts/g11_process_group_rss_failure_analysis.json`；
- `artifacts/g11_process_group_rss_failure_environment.json`；
- `benchmarks/processed/g11_process_group_rss_failure.json`；
- `benchmarks/raw/g11/failures/process_group_rss/`。

修复后 monitor 从 supervisor PID 递归遍历所有 descendants，不受新 session/process group 影响；
单元测试专门创建 `start_new_session=True` 的 child 验证它仍被采到。正式记录每轮
`max_process_count=7`，prefix-only 峰值约 4.06–4.12 GB，LMCache 约 6.04–6.06 GB，与 2 GiB
CPU pool 的额外常驻开销相符。失败矩阵不作为 G11 完成证据。

## 当前官方部署边界

LMCache 当前官方 quickstart 将 multiprocess（MP）模式标为推荐方案；MP 让 LMCache 作为独立
服务运行，支持管理/观测接口和多 engine 共享。官方仍支持 in-process 模式，并将它描述为适合
单命令、单节点实验。参考：

- <https://docs.lmcache.ai/getting_started/quickstart.html>
- <https://docs.lmcache.ai/kv_cache/storage_backends/cpu_ram.html>

G11 使用的是同机 in-process dynamic connector，目的是受控验证 CPU 容量层，不声称已经实现
MP、多 engine 共享、跨机缓存、disaggregated prefill、故障后 cache 存活或生产观测面。若进入
生产化阶段，应另立 MP 对照和故障恢复验收，而不是从本报告外推。

## 复现与验收

正式输出默认拒绝覆盖。第一次复现可运行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g11_lmcache_matrix.py
```

仓库已有正式结果时，请指定全新路径：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g11_lmcache_matrix.py \
  --raw-root benchmarks/raw/g11/reproduction-01 \
  --output artifacts/g11_reproduction_01.json \
  --processed-output benchmarks/processed/g11_reproduction_01.json \
  --environment-output artifacts/g11_reproduction_01_environment.json
```

机器验收：

```bash
jq -e '
  .pass == true and
  (.validation_failures | length) == 0 and
  (.records | length) == 6 and
  ([.records[] | select(.pass == true)] | length) == 6 and
  ([.records[] | select(.variant == "prefix_only") |
      .workload.revisit.cached_prompt_tokens] == [0,0,0]) and
  ([.records[] | select(.variant == "lmcache_cpu") |
      .workload.revisit.cached_prompt_tokens] == [7167,7167,7167])
' artifacts/g11_lmcache_cpu_offload_matrix.json
```

测试：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_lmcache_offload.py \
  tests/unit/test_g11_runner.py \
  tests/unit/test_runtime_config.py \
  tests/unit/test_vllm_engine.py

env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q
```

## 验收边界

G11 完成的支持域是：当前双 GPU 主机的一张 GPU、Qwen2.5-0.5B、BF16 KV、vLLM 0.25.1、
LMCache 0.5.1、2 GiB 本地 CPU backend、256-token chunk、顺序 7,168-token 前缀和三轮独立
冷启动。

它证明了配置转发、稳定 hash、CPU backend 启动、超过 GPU 容量后的外部命中、真实存取带宽、
TTFT/E2E、CPU 内存代价和失败审计。它不证明大模型、TP、多租户、高并发、MP server、远端
backend、跨 engine 共享、async loading、CacheBlend 或 disaggregated prefill。后续若改变这些
变量，必须重新做容量、命中、正确性与故障边界实验。
