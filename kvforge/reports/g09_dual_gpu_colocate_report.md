# G09 双卡 FSDP2 Trainer + 双卡 TP2 vLLM Colocate 验收报告

日期：2026-07-16

正式实现与实验 commit：`ebc8635b8fe3536272b2aeba2eea956471800925`

## 结论

G09 已完成代码、单元测试、三轮真实双 GPU 运行、0.1 秒 NVML 时序、物理 TP worker 分片哈希、
FSDP2 Profiler、原始日志、失败实验、正式报告和零基础教程。三轮 fresh-server 实验均通过：

| 验收项 | 正式结果 |
| --- | --- |
| vLLM 放置 | 两张物理 GPU 上的 TP=2，三轮均 fresh server |
| Trainer 放置 | 同两张物理 GPU 上 `torchrun --nproc-per-node=2` 的 composable FSDP2 |
| 分阶段复用 | vLLM Ready → Level-1 Sleep → FSDP2 → Wake → vLLM Ready |
| Sleep 释放 | GPU 0 平均 9.71 GiB；GPU 1 平均 9.72 GiB |
| FSDP2 NVML 峰值 | 两张卡均为 4.11 GiB |
| Trainer 自报 peak reserved | 两个 rank 均为 1.66 GiB |
| 双卡通信 | 两个 rank 的 Profiler 都捕获到真实 NCCL device time |
| 生命周期 Hash | 3/3 轮的两个 TP shard 组合 Hash 在前后完全一致 |
| 确定性生成 | 3/3 轮 text 和 16 个 token id 前后完全一致 |
| 方法学 | 3 次独立启动、clean commit、原始时序与聚合互相可追溯 |

这里验证的是“同一组双卡的安全分阶段复用”。FSDP2 阶段使用项目已经审计的 SFT Trainer；
GRPO loss、Policy 更新与 Weight Transfer 由 M4、G10–G13 分别验证。本报告不会把 SFT 生命周期
实验改名为“分布式 GRPO”。

## 对应 `RL_VLLM.md` 的要求

`RL_VLLM.md` 把 RL-Colocate 定义为：两张卡同时属于 FSDP2 Trainer 和 vLLM，但生成与训练分阶段
执行。G09 缺口要求的证据逐项对应如下：

| 要求 | 实现 | 证据 |
| --- | --- | --- |
| 真正双卡 vLLM | `parallel_mode: tp`、`tensor_parallel_size: 2`、设备 `[0,1]` | 每轮两个不同 device 的 worker shard hash |
| 真正双卡 FSDP2 | `torch.distributed.fsdp.fully_shard`、world size 2 | trainer result、rank 0/1 runtime、NCCL Profiler |
| 同卡分阶段复用 | vLLM 进程 Sleep 时启动同设备的 torchrun | phase timeline + 双 GPU NVML samples |
| Sleep/Wake | level 1 CPU 权重备份后释放 GPU allocation | `/sleep`、`/is_sleeping`、`/wake_up` 响应与日志 |
| 峰值显存 | 0.1 秒采样两个物理 GPU | `nvml-samples.json`、`phase-statistics.json` |
| step timeline | 训练器记录每步系统单调时钟起止 | 每轮两条 `step_timeline`，嵌套在 FSDP2 phase 内 |
| hash | 每个物理 TP shard 独立 hash，再做顺序无关组合 | before/after 组合 hash 完全相同 |
| 可复现性 | 三轮 fresh server、clean commit、配置/数据 hash | provenance 与 raw 文件 SHA256 |

## 生命周期设计

正式流程为：

```text
两张 GPU 空闲
  ↓
TP2 vLLM 加载模型和 KV Cache
  ↓  pause(wait)
Level-1 Sleep：权重备份到 CPU，GPU 权重和 KV allocation 释放
  ↓
同两张 GPU 启动 2-rank FSDP2 Trainer
  ↓
Trainer 完成并退出，释放训练侧 CUDA context
  ↓
vLLM Wake：从 CPU 备份恢复同一份旧 Policy
  ↓  resume
确定性生成 + 两个物理 TP shard Hash 验证
```

这不是两个服务同时抢占 GPU 显存，而是“进程可以共存、GPU 重资产按 phase 交接”。vLLM 的 API
进程和 worker 在 Sleep 期间仍存在，因此不需要重新经历完整服务启动；训练结束后可以快速 Wake。

## 为什么正式实验使用 Sleep Level 1

第一次实现错误地把 Level 2 当作可直接恢复的休眠。真实负实验表明：

- Level 2 每张卡释放约 9.80 GiB；
- 但它直接丢弃权重，并不创建 CPU 备份；
- 仅调用 `wake_up` 会重新分配显存，却没有恢复模型值；
- 两个原本不同的 TP shard 最终变成相同异常 hash；
- 固定探针从正常句子变成 16 个 token id `0`，文本为 16 个 `!`。

负实验保存于：

- `artifacts/g09_level2_discard_failure.json`
- `benchmarks/raw/g09_colocate/0938cdbcb8a1/repeat-1/`

因此安全规则是：

| Sleep 等级 | 权重语义 | 可否直接 Wake 后推理 |
| --- | --- | --- |
| Level 1 | GPU 权重备份到 CPU，GPU allocation 释放 | 可以，但仍必须做 hash/输出检查 |
| Level 2 | 权重和 KV 都丢弃 | 不可以；必须先 reload 或 weight transfer |

Level 2 本身不是错误；错误是缺少重新注入权重却继续推理。正式 G09 验证“未更新 Policy 的生命周期
保持”，所以选择 Level 1。真实 Policy 更新后的注入由独立 Weight Sync 实验负责。

## 实现说明

### TP worker 物理 Hash

旧的 `VLLMControlClient.receiver_hash()` 假设所有 worker 权重相同，这只适合 TP=1 或副本场景。
TP=2 时不同 worker 保存不同 shard，两个 hash 本来就应不同。新增的 `receiver_hashes()`：

1. 调用 vLLM `/collective_rpc`；
2. 让每个物理 worker 执行 `kvforge_parameter_hash`；
3. 返回每个 worker 的 SHA256、tensor 数、字节数和 device；
4. 不错误要求两个 shard 相等。

`combine_tp_worker_hashes()` 对 worker 记录按 device 和 hash 规范排序，再对规范 JSON 做 SHA256。
这样 RPC 返回顺序改变不会造成假失败，而任意一个 shard 的值、shape、dtype、名字或字节数改变都会
改变组合 hash。

正式三轮的组合 hash 都是：

```text
3823517adcb691f79736cdb48e3807676019c3e7a527d9656ead47ccf36754a5
```

每轮均包含两个不同 shard：170 个 tensor/worker、494,076,672 bytes/worker，总计 340 个 tensor、
988,153,344 bytes。

### Phase-aligned NVML

`PhaseNvmlMonitor` 在独立线程中每 0.1 秒读取两个物理 GPU 的：

- used/total memory；
- GPU utilization；
- memory utilization；
- power；
- UUID；
- 相对同一 monotonic anchor 的时间。

主流程在关键边界调用 `mark()`。聚合器不会重新排序 phase，也不会用最近点猜测缺失阶段；缺少任何
必需阶段或时间不严格递增都会直接失败。

### Trainer step timeline

SFT Trainer 为每个 optimizer step 新增：

- `step_started_monotonic_s`；
- `step_completed_monotonic_s`；
- `training_offset_start_s`；
- `training_offset_end_s`。

父进程和两个 torchrun 子进程使用同一系统 monotonic clock。G09 将 rank 0 的 step 起止换算到
NVML anchor，强制检查两步均位于 `fsdp2_active` 与 `fsdp2_complete` 之间，且互不重叠。

### 进程隔离

第一次重新运行 level-1 时，前一次人工中断留下了 8269 端口的旧 vLLM。普通健康检查可能误连旧
服务。Runner 随后增加：

- 启动前实际 bind 检查端口必须空闲；
- health 返回后继续等待并确认本次 supervisor 仍存活；
- 每轮退出后等待端口真实释放；
- `KeyboardInterrupt` 不再被当作普通 repeat failure 后继续下一轮。

这个基础设施污染没有被包装成模型失败，也没有进入正式矩阵。

## 正式方法学

配置：

- Serving：`configs/serve/qwen_g09_tp2_colocate.yaml`
- Training：`configs/train/qwen_g09_fsdp2_colocate.yaml`
- 数据：`data/sft/math_train.jsonl`
- 模型：本地 Qwen2.5-0.5B-Instruct BF16
- GPU：物理 0 和 1
- vLLM：TP=2、eager、prefix cache、chunked prefill、sleep mode
- Trainer：FSDP2、BF16、LoRA、activation checkpointing、fused AdamW
- Train steps：2
- 重复：3 次 fresh server
- NVML：0.1 秒
- 稳定回退：`NCCL_P2P_DISABLE=1`、关闭 vLLM custom all-reduce

正式 Runner 启动时要求 Git worktree 干净，并把当前 commit、branch、依赖版本、环境锁、配置和数据
SHA256 写入 provenance。正式运行中产生文件不会改变“实现 commit”；artifact 明确区分实现版本与
结果提交。

## 结果

### 控制面延迟

| 指标 | n | 均值 | population std | 95% CI 半宽 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level-1 Sleep | 3 | 0.3702 s | 0.0097 s | 0.0109 s | 0.3566 s | 0.3785 s |
| Wake | 3 | 0.0582 s | 0.0005 s | 0.0006 s | 0.0577 s | 0.0589 s |
| Trainer 子进程 | 3 | 16.1807 s | 0.0628 s | 0.0711 s | 16.0971 s | 16.2485 s |

Sleep 比 Wake 慢，因为 Level 1 需要把权重复制到 CPU 备份；这部分 CPU 内存和 PCIe 传输代价不能
忽略。Trainer 子进程时间包含 torchrun、模型加载、FSDP wrapping、两步训练、Profiler 和 checkpoint，
不是只包含 kernel 时间。

### 显存

| GPU | Sleep 平均释放 | FSDP2 phase NVML 峰值 | Trainer peak reserved/rank |
| ---: | ---: | ---: | ---: |
| 0 | 9.71 GiB | 4.11 GiB | 1.66 GiB |
| 1 | 9.72 GiB | 4.11 GiB | 1.66 GiB |

NVML 记录整张卡的进程总量；Trainer 的 `peak_reserved` 只记录当前 rank 的 PyTorch caching allocator。
两者定义不同，所以不能要求数值相等。NVML 更适合证明整个 phase 的物理卡峰值，Trainer 指标适合
分析 PyTorch 内部 reserved/allocated。

### FSDP2 与 NCCL

每轮 Trainer 均报告：

```text
API: torch.distributed.fsdp.fully_shard (FSDP2)
world_size: 2
sharded_layers: 24
param_dtype: bfloat16
reduce_dtype: float32
rank trainable hash match: true
```

两个 rank 的 Profiler 都有非零 `communication_self_device_time_us`，并捕获
`ncclDevKernel_AllGather`、`ncclDevKernel_ReduceScatter` 与 NCCL all-reduce 等实际 device operator。
因此这不是把单卡训练命令复制两次的伪双卡实验。

### Step timeline

以第一轮为例：

| Step | NVML anchor 起点 | 终点 | 计算 step time | Loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 26.9059 s | 27.2179 s | 0.3095 s | 1.70709 |
| 2 | 27.2180 s | 27.4063 s | 0.1861 s | 1.33426 |

三轮的两步都严格包含在 FSDP2 phase 内，第二步起点不早于第一步终点。

### Hash 与生成一致性

每轮都同时通过两个门：

1. 两个物理 TP shard 的规范组合 hash 前后相同；
2. 固定 prompt、temperature 0、seed 20260716 的 text 和 token ids 前后相同。

只看 API 健康状态无法发现 level-2 的未初始化权重；只看输出也可能碰巧不敏感。Hash 与输出双门
分别覆盖参数身份和端到端推理行为。

## 原始证据

正式总 artifact：

- `artifacts/g09_fsdp2_tp2_colocate.json`

正式 raw：

- `benchmarks/raw/g09_colocate/ebc8635b8fe3/run-provenance.json`
- `benchmarks/raw/g09_colocate/ebc8635b8fe3/repeat-1/`
- `benchmarks/raw/g09_colocate/ebc8635b8fe3/repeat-2/`
- `benchmarks/raw/g09_colocate/ebc8635b8fe3/repeat-3/`

每轮包含：

- vLLM engine/supervisor 日志；
- FSDP2 trainer 日志与结构化 result；
- 两个 rank 的 Profiler trace/summary；
- Distributed Checkpoint；
- 0.1 秒 NVML samples；
- phase timeline/statistics；
- 带文件 SHA256 的 repeat summary。

正确性测试：

```bash
python -m pytest -q tests/correctness/test_g09_artifact.py
```

该测试重新读取 raw 文件并计算 SHA256，不只相信聚合 artifact 的布尔字段。

## 不能外推的边界

1. 正式模型是 0.5B；G09 证明机制与双卡物理复用，不代表 20B–70B 的容量已经实测。
2. FSDP2 phase 是 SFT；它不证明 FSDP2 GRPO Trainer 已实现。
3. Level 1 需要 CPU 权重备份；更大模型可能受主机内存和 PCIe 带宽限制。
4. Level 2 必须与 reload/weight transfer 组合；不能直接 Wake 推理。
5. 当前主机的稳定 NCCL 路径禁用 P2P；其他机器应重新测量，不能照抄性能数值。
6. 本实验比较生命周期，不重新给出 Split 与 Colocate 的完整吞吐优劣；E7 已有独立对照，G20 将补
   多模型容量边界。

## 最终判定

G09 的“真正双卡分阶段复用、Sleep、峰值显存、step timeline、hash”全部有真实代码、测试、三轮
GPU artifact、失败边界、报告和教程支撑，状态可以从 `待实现` 改为 `已完成`。
