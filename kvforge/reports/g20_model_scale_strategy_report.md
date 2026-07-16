# G20 多模型规模与放置边界验收报告

日期：2026-07-16

正式实现与实验 commit：`d5b914f6cd9126e54ed8a65b9239781caa397a3e`

## 结论

G20 已完成本机模型 inventory、两种真实因果语言模型的 Single/TP2 load+generate 矩阵、7B–70B
逐档容量下界、逐档环境阻塞、放置策略、原始日志、正确性测试、正式报告和零基础教程。

证据分为三个等级，报告不会混用：

| 等级 | 能证明什么 | 本次结果 |
| --- | --- | --- |
| 真实运行 | 当前 checkpoint、运行时、配置和硬件可以加载并生成 | 0.5B/1.5B 的 Single/TP2 各 3 次全部成功 |
| 数学不可能下界 | 即使忽略所有 overhead 也超过物理显存，因此必然不能放入 | 60B/70B BF16 单卡不可放 |
| 明确环境阻塞 | 当前没有 checkpoint，不能声称 runtime、KV 或性能 | 7/14/20/40/60/70B 全部逐档记录 blocker |

最终边界：

- **实测单卡可放**：Qwen2.5-1.5B-Instruct，1,543,714,304 参数，3,087,467,144-byte
  BF16 checkpoint，三次 fresh Single load+generate 全通过。
- **严格单卡不可放**：名义 60B BF16 的纯权重最低为 120,000,000,000 bytes（111.76 GiB），
  已高于单卡 NVML 物理总显存 102,641,958,912 bytes（95.59 GiB）。
- **未实测 7B–70B**：当前两个 Hugging Face cache 中没有任何完整的 7B–70B causal LM
  checkpoint；正式运行不联网下载，因此六档均为 `blocked_missing_checkpoint`。

`pass=true` 表示“所有可运行项均真实运行、所有不可运行项均有逐档 blocker，并建立了至少一个
可放和一个不可放边界”，不表示 7B–70B 已经运行。

## 为什么需要三种证据等级

模型容量常见的错误有两种：

1. 只看参数量公式，看到小于显存就宣布“能跑”；
2. 本地没有模型，却把理论配置写成实测结果。

第一种忽略了 CUDA context、allocator、加载临时 buffer、quant scale、NCCL workspace、KV Cache、
activation 和 sampler。第二种直接失去可复现性。

本项目使用单向严格规则：

```text
纯权重下界 > 物理显存  → 可以严格证明不能放入
纯权重下界 <= 物理显存 → 只能说未被下界排除，必须真实加载
```

因此，40B BF16 的权重下界 74.51 GiB 低于 95.59 GiB，但报告不会说 40B 一定可放；60B BF16
的下界 111.76 GiB 高于物理总量，可以在没有 checkpoint 的情况下证明单卡不可能。

## 当前主机与模型 inventory

### GPU

正式运行直接通过 NVML 读取，而不是复用旧文字记录：

| GPU | 型号 | Compute Capability | 物理总显存 | 正式运行前 compute process |
| ---: | --- | --- | ---: | ---: |
| 0 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 12.0 | 102,641,958,912 B / 95.59 GiB | 0 |
| 1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 12.0 | 102,641,958,912 B / 95.59 GiB | 0 |

容量下界使用“物理总显存”，这是最宽松的比较。如果纯权重连物理总量都超过，结论不会受到桌面
占用或其他 runtime overhead 的影响。

### 扫描范围

正式 inventory 扫描：

```text
/home/wenlong/llmads/infra-formyself/.cache/huggingface/hub
/home/wenlong/.cache/huggingface/hub
```

未访问网络。扫描到四个完整 snapshot：

| Repo | 类型 | 参数 | Weight bytes | 是否 causal LM |
| --- | --- | ---: | ---: | --- |
| Qwen/Qwen2.5-0.5B-Instruct | Qwen2 | 494,032,768 | 988,097,824 | 是 |
| Qwen/Qwen2.5-1.5B-Instruct | Qwen2 | 1,543,714,304 | 3,087,467,144 | 是 |
| BAAI/bge-small-en-v1.5 | BERT embedding | 33,360,512 | 133,466,304 | 否 |
| BAAI/bge-small-zh-v1.5 | BERT embedding | 23,954,432 | 95,827,648 | 否 |

BGE checkpoint 真实存在，但不是 causal LM，不进入 vLLM generation 规模矩阵。把所有“模型文件”
不加区分地当作生成模型会造成错误覆盖。

Inventory 直接解析 safetensors header 统计 tensor shape/dtype/parameter count，并对权重文件做
SHA256；不会从仓库名字里的 `0.5B` 或 `1.5B` 猜参数量。

## 真实运行矩阵

### 方法

四个配置：

- `configs/serve/qwen_g20_05b_single.yaml`
- `configs/serve/qwen_g20_05b_tp2.yaml`
- `configs/serve/qwen_g20_15b_single.yaml`
- `configs/serve/qwen_g20_15b_tp2.yaml`

每个配置运行三次 fresh server，共 12 个 cell。每次：

1. 要求两张 GPU 没有 compute process；
2. 要求配置端口可 bind；
3. 启动当前 commit 的 KVForge supervisor 和隔离 vLLM runtime；
4. 等待 health 后再次确认当前 supervisor 存活，避免误连旧服务；
5. 读取 ready NVML，验证目标 GPU 有 worker 和大于 512 MiB allocation 增量；
6. 固定 seed/temperature 生成 8 token 并返回 token ids；
7. 关闭服务，等待端口释放和 GPU compute process 清空；
8. 保存配置 hash、请求结果、三次 NVML snapshot、engine log 及 SHA256。

Single 使用 GPU 0；TP2 使用 GPU 0/1 并关闭当前主机不稳定的 custom all-reduce/P2P 路径。

### 结果

| 模型 | 模式 | 成功/总数 | Startup 均值 | Probe latency 均值 | 三轮 token exact |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-0.5B | Single | 3/3 | 14.350 s | 66.18 ms | 是 |
| Qwen2.5-0.5B | TP2 | 3/3 | 18.688 s | 118.61 ms | 是 |
| Qwen2.5-1.5B | Single | 3/3 | 14.517 s | 71.05 ms | 是 |
| Qwen2.5-1.5B | TP2 | 3/3 | 18.687 s | 129.19 ms | 是 |

这两个模型单卡都能放下。当前短请求中，TP2 启动和 probe 都更慢：

- 0.5B TP2/Single startup 比约 1.30×，probe latency 比约 1.79×；
- 1.5B TP2/Single startup 比约 1.29×，probe latency 比约 1.82×。

这不是完整吞吐 benchmark，不应把 8-token probe 当成 TP/DP 性能结论；但它足以说明“TP2 能加载”
不等于“应该选 TP2”。对单卡可放的小模型，吞吐目标通常优先考虑 DP2 独立副本，低并发/低延迟
目标可选 Single；TP2 主要是容量手段。完整并发性能边界由 M1/E2 的请求矩阵给出。

### 为什么 NVML 显存不能当作权重 footprint

四个配置都使用 `gpu_memory_utilization=0.10`。vLLM 会按该预算预留 KV/allocator 空间，因此 ready
NVML 更接近“配置后的运行时总 allocation”，不是模型权重文件大小。G20 将：

- checkpoint header/文件用于权重与参数证据；
- NVML 用于验证真实 GPU worker、目标设备和退出清理；
- 不用 `ready memory - baseline` 反推参数量。

## 7B–70B 名义规模矩阵

每档使用十进制参数名义值，例如 `60B = 60,000,000,000` parameters。以下是纯 payload 下界；
没有 scale、zero point、group metadata、padding、workspace、KV 或临时 buffer。

| 档位 | BF16 16-bit 下界 | FP8/INT8 8-bit 下界 | INT4 4-bit 下界 | BF16 单卡物理结论 |
| --- | ---: | ---: | ---: | --- |
| 7B | 13.04 GiB | 6.52 GiB | 3.26 GiB | 下界未排除，需真实加载 |
| 14B | 26.08 GiB | 13.04 GiB | 6.52 GiB | 下界未排除，需真实加载 |
| 20B | 37.25 GiB | 18.63 GiB | 9.31 GiB | 下界未排除，需真实加载 |
| 40B | 74.51 GiB | 37.25 GiB | 18.63 GiB | 下界未排除，需真实加载 |
| 60B | 111.76 GiB | 55.88 GiB | 27.94 GiB | **纯权重已超过 95.59 GiB，必然不可放** |
| 70B | 130.39 GiB | 65.19 GiB | 32.60 GiB | **纯权重已超过 95.59 GiB，必然不可放** |

单卡 BF16 的物理参数上限为：

```text
102,641,958,912 bytes / 2 bytes-per-parameter
= 51,320,979,456 parameters
```

这是完全忽略 overhead 的绝对上限。按 90% operational budget，则纯权重约在 46.19B 参数就会超过
预算；真实 runtime 边界通常更低。

### TP2 下界

把纯权重平均分给两卡：

| 档位 | BF16 TP2 纯权重/卡 | 是否被物理总量直接排除 |
| --- | ---: | --- |
| 40B | 37.25 GiB | 否，仍需真实加载 |
| 60B | 55.88 GiB | 否，仍需真实加载 |
| 70B | 65.19 GiB | 否，仍需真实加载 |

TP2 下界小于显存只表示“没有被纯权重数学下界排除”。缺少具体模型 config 时，KV bytes/token、
临时 buffer、kernel workspace、是否支持 TP、量化格式和最大上下文都未知。

### 量化下界

70B 的 8-bit 纯 payload 为 65.19 GiB，4-bit 为 32.60 GiB，看似可放单卡；但不能直接推出 AWQ、
GPTQ 或 FP8 checkpoint 可运行，因为实际还包含：

- scale/zero point；
- group metadata 与 padding；
- 未量化 embedding/head/norm；
- dequant workspace；
- CUDA graph/compile buffer；
- KV Cache 与 sampler；
- 格式、architecture、GPU compute capability 与 vLLM kernel 支持。

当前 cache 没有任何 7B–70B 量化 checkpoint，所以量化行同样是 `blocked_missing_checkpoint`。

## 六档环境 blocker

| Tier ID | 名义参数 | Runtime 状态 | Blocker |
| --- | ---: | --- | --- |
| `small_7b` | 7B | `blocked_missing_checkpoint` | 两个 cache 均无完整该档 causal LM |
| `small_14b` | 14B | `blocked_missing_checkpoint` | 同上 |
| `medium_20b` | 20B | `blocked_missing_checkpoint` | 同上 |
| `medium_40b` | 40B | `blocked_missing_checkpoint` | 同上 |
| `large_60b` | 60B | `blocked_missing_checkpoint` | 同上；另有 BF16 single 非适配证明 |
| `large_70b` | 70B | `blocked_missing_checkpoint` | 同上；另有 BF16 single 非适配证明 |

Blocker 记录扫描根、所有发现的 repo id、缺失 checkpoint、`performance_status=not_run` 和
`kv_capacity_status=unknown_without_model_architecture`。没有用“理论可能”填充 TTFT/吞吐/KV 数字。

## 放置策略

### 已实测 0.5B/1.5B

| 目标 | 推荐候选 | 原因 |
| --- | --- | --- |
| 单请求/低并发延迟 | Single | 单卡真实可放，避免 TP 层间通信 |
| 高并发总吞吐 | DP2 | 每卡一个完整副本，是否更优由真实 workload 验证 |
| 容量演示或 TP 正确性 | TP2 | 已实测可加载，但当前 probe 更慢且容量上不需要 |

### 7B–40B BF16

权重下界没有直接排除单卡，但没有本地 checkpoint。拿到模型后应按顺序：

1. inventory 真实 config/parameter/weight bytes；
2. 单卡最短 context load smoke；
3. 记录 startup/ready NVML；
4. 再扩大 context/KV budget；
5. 单卡可放时比较 Single/DP2/TP2；
6. 单卡不可放时进入 TP2。

### 60B–70B BF16

Single 已被纯权重排除。候选只有：

- TP2；
- 支持的权重量化后 Single 或 TP2；
- 更大/更多 GPU；
- CPU/disk offload（有明显性能代价）。

当前两张 95.59 GiB GPU 的 TP2 权重下界尚未排除 60B/70B，但没有 checkpoint，不能宣布可跑。

## 原始证据

正式总 artifact：

- `artifacts/g20_model_scale_strategy.json`

正式 raw 根：

- `benchmarks/raw/g20_model_scale/d5b914f6cd91/`

根目录文件：

- `run-provenance.json`
- `live-hardware.json`
- `local-checkpoint-inventory.json`
- `nominal-capacity-floors.json`

每个模型/模式/repeat 目录包含：

- `record.json`
- supervisor log；
- vLLM engine log；
- baseline/ready/after-shutdown NVML；
- request output/token ids；
- 配置和日志 SHA256。

正确性测试：

```bash
python -m pytest -q tests/correctness/test_g20_artifact.py
```

测试会重新计算 raw/log SHA256，并强制检查六档都是 blocker、60B 是数学 non-fit 而非伪造 OOM。

## 如何解除 blocker

若以后提供一个本地 7B–70B checkpoint，应新增独立正式 run，而不是手改现有 artifact：

1. 把完整 snapshot 放入显式 cache/root；
2. 确认 config、tokenizer、全部 weight shard 存在；
3. 运行 inventory，记录 SHA256；
4. 根据 declared/native dtype 创建 Single/TP2 config；
5. 从短 context、低 memory utilization 开始真实 load；
6. 保存失败（OOM、unsupported architecture、quant kernel）或成功日志；
7. 至少三次 fresh run；
8. 更新 tier 的 runtime 状态与教程。

网络可用不等于自动获得下载授权或磁盘预算。本次正式实验主动不联网，使环境边界可复现。

## 不能外推的边界

1. 0.5B/1.5B 的 8-token probe 不是吞吐 benchmark。
2. vLLM `gpu_memory_utilization=0.10` 的 NVML reservation 不是权重 footprint。
3. 40B 权重下界可放不表示 40B runtime 可放。
4. 60B/70B BF16 单卡不适配是严格结论，但 TP2 是否适配仍未实测。
5. FP8/INT4 下界不证明任何具体 AWQ/GPTQ/FP8 checkpoint 可加载。
6. 名义 B 参数是边界输入，不对应一个具体 architecture；KV bytes/token 不能从 B 数推导。
7. 当前 topology 为 PCIe/PHB 且稳定路径禁用 P2P，TP 性能不能外推到 NVLink 主机。

## 最终判定

G20 已满足“至少一个单卡可放与一个单卡不可放边界；7B–70B 未跑项逐档实测或明确环境阻塞”：

- 单卡可放由最大的本地 1.5B checkpoint 三轮真实 vLLM load+generate 证明；
- 单卡不可放由 60B BF16 纯权重下界超过物理显存证明；
- 7/14/20/40/60/70B 六档全部有明确 `blocked_missing_checkpoint`，没有伪造性能。

因此 G20 可以标记为 `已完成`，同时保持大模型 runtime 未实测的诚实边界。
