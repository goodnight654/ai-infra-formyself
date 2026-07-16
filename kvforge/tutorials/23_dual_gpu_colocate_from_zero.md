# 从零理解并复现双卡 FSDP2 + TP2 vLLM Colocate

本章对应 `RL_VLLM.md` 的 G09。目标不是让你复制一条命令后看到绿色 `pass`，而是让你能回答：

1. TP2 和 FSDP2 分别在“分”什么？
2. 为什么同两张 GPU 能先推理、再训练、再推理？
3. vLLM Sleep Level 1 和 Level 2 有什么本质区别？
4. 怎样证明训练确实用了两张卡，而不是两个假进程？
5. 怎样证明 Wake 后的模型仍然正确？
6. 怎样从 NVML 时序、step timeline、hash 和日志定位失败？

如果你此前没接触过分布式训练或 vLLM，可以从头顺序阅读。每一节都会先解释概念，再给命令和
验收方法。

---

## 1. 本章最终会得到什么

运行正式命令后，你会得到三类结果：

```text
artifacts/g09_fsdp2_tp2_colocate.json
benchmarks/raw/g09_colocate/<implementation-commit>/
reports/g09_dual_gpu_colocate_report.md
```

总 artifact 回答“是否通过”；raw 目录回答“凭什么通过”；报告回答“结果意味着什么、不能意味着
什么”。三者缺一不可。

正式验收包含三次独立重复。每次都经历：

```text
启动新的双卡 TP2 vLLM
  → 固定输入生成 + 两个 TP shard hash
  → pause
  → Sleep Level 1
  → 同两张卡运行双 rank FSDP2
  → Trainer 退出
  → Wake + resume
  → 再次固定输入生成 + 两个 TP shard hash
  → 对比前后结果
  → 关闭服务，确认端口释放
```

这不是模拟器。vLLM、CUDA、NCCL、PyTorch FSDP2 和 NVML 都在当前双 GPU 主机上真实运行。

---

## 2. 前置知识：先把几个名词说成人话

### 2.1 GPU 显存是什么

模型推理或训练时，GPU 显存主要放：

- 模型参数；
- 临时 activation；
- 梯度；
- optimizer state；
- 推理侧 KV Cache；
- CUDA/NCCL workspace；
- PyTorch 或 vLLM 的内存池。

如果两个大系统同时把这些内容放在同一张卡上，显存总量可能超过物理容量，CUDA 就会报 OOM。
Colocate 的核心不是“强行同时运行”，而是让推理和训练按阶段交接显存。

### 2.2 Tensor Parallel（TP）是什么

Tensor Parallel 把一个模型层里的大 tensor 切给多张 GPU。以一个很大的线性层为例：

```text
完整 weight matrix
┌────────────────────────────┐
│             │              │
│  GPU 0 shard│  GPU 1 shard │
│             │              │
└────────────────────────────┘
```

一次推理需要两个 shard 协同计算，所以两个 worker 的参数 hash 本来就不应相等。TP 的常见用途是：

- 模型单卡放不下；
- 希望把每层计算分摊给两张卡；
- 愿意承担逐层通信开销。

本章 vLLM 使用 TP=2。

### 2.3 FSDP2 是什么

FSDP 是 Fully Sharded Data Parallel。训练时，它把参数、梯度和 optimizer state 分片；需要计算
某层时通过 collective 暂时聚合，计算后再重新分片。

本项目使用 composable FSDP2 API：

```python
from torch.distributed.fsdp import fully_shard
```

它不是旧的 `FullyShardedDataParallel(...)` wrapper。正式 result 必须明确报告：

```text
torch.distributed.fsdp.fully_shard (FSDP2)
```

本章 Trainer 使用两个进程、两个 rank：

```text
rank 0 → cuda:0
rank 1 → cuda:1
```

### 2.4 TP2 和 FSDP2 为什么能用同两张卡

因为它们不在同一时刻持有完整 GPU allocation：

```text
时间 ───────────────────────────────────────────────→

vLLM     [ Ready / TP2 ] [ Sleep................ ] [ Ready / TP2 ]
Trainer                  [ load ][ FSDP2 ][ exit ]

GPU 0    vLLM shard 0      FSDP rank 0              vLLM shard 0
GPU 1    vLLM shard 1      FSDP rank 1              vLLM shard 1
```

这叫“分阶段复用”或 phased reuse。

### 2.5 Colocate 和 Split 的区别

Split 模式通常是：

```text
GPU 0：Trainer
GPU 1：vLLM
```

优点是两边可并行；缺点是每边只有一张卡。

Colocate 模式是：

```text
GPU 0：FSDP rank 0 + vLLM TP rank 0（分阶段）
GPU 1：FSDP rank 1 + vLLM TP rank 1（分阶段）
```

优点是每个阶段都能使用两张卡；缺点是需要 Sleep/Wake、权重生命周期和调度控制。

---

## 3. 最重要的概念：Sleep Level 1 与 Level 2

初学者最容易在这里犯错。

### 3.1 Level 1

直观过程：

```text
GPU 上的权重 ──复制──> CPU 备份
GPU 权重 allocation ──释放
GPU KV Cache ──丢弃
```

Wake 时：

```text
CPU 权重备份 ──复制回──> GPU
重新分配 KV Cache
```

因此，未改变 Policy 时，Level 1 可以直接 Wake 回到原模型。代价是：

- 占用 CPU 内存；
- Sleep 时需要 GPU→CPU 传输；
- Wake 时需要 CPU→GPU 传输。

### 3.2 Level 2

直观过程：

```text
GPU 权重 ──直接丢弃
GPU KV Cache ──直接丢弃
CPU 不保存权重备份
```

Wake 只会重新创建 GPU allocation，不会凭空知道原模型参数。正确的 Level-2 流程必须包含：

```text
Sleep Level 2
  → Trainer 更新 Policy
  → reload checkpoint 或 weight transfer
  → Wake/恢复 KV allocation
  → hash 与生成验证
```

如果跳过 reload/transfer，API 可能仍返回 HTTP 200，但输出是错的。

### 3.3 本项目真实遇到的 Level-2 失败

第一次 G09 使用 Level 2，然后直接 Wake。结果：

```text
Before token ids:
[34907, 4532, 44378, 374, 2989, 1576, 432, 6147,
 601, 311, 1281, 19898, 911, 279, 3853, 3118]

After token ids:
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

After text:
!!!!!!!!!!!!!!!!
```

更关键的是，原本两个不同 TP shard 的 hash 在 Wake 后变成同一个异常值。这证明问题不是“生成
随机性”，而是权重内容已经无效。

失败证据：

```text
artifacts/g09_level2_discard_failure.json
benchmarks/raw/g09_colocate/0938cdbcb8a1/repeat-1/
```

正式 G09 要验证“未更新 Policy 的安全生命周期”，所以使用 Level 1。

记忆口诀：

```text
Level 1：有 CPU 备份，可以恢复旧权重。
Level 2：没有备份，必须重新注入权重。
```

---

## 4. 先认识本章代码与配置

从项目根目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

关键文件：

```text
configs/serve/qwen_g09_tp2_colocate.yaml
configs/train/qwen_g09_fsdp2_colocate.yaml
kvforge/observability/colocate.py
kvforge/rl/weight_sync.py
kvforge/rl/vllm_worker_extension.py
kvforge/train/sft.py
scripts/run_g09_colocate.py
tests/unit/test_colocate_observability.py
tests/correctness/test_g09_artifact.py
```

它们的职责分别是：

| 文件 | 职责 |
| --- | --- |
| serve YAML | 描述 TP2 vLLM、端口、显存比例、Sleep 与 worker extension |
| train YAML | 描述两 rank FSDP2、LoRA、数据、steps 和 Profiler |
| `colocate.py` | NVML phase 采样、TP shard 组合 hash、timeline 校验 |
| `weight_sync.py` | vLLM pause/sleep/wake/is_sleeping 与 worker hash RPC |
| worker extension | 在 vLLM 物理 worker 内读取并 hash 本地参数 shard |
| `sft.py` | 真实训练和 optimizer step 单调时钟记录 |
| runner | 编排三轮完整生命周期并生成 artifact |
| unit tests | 验证纯逻辑不变量 |
| correctness test | 重新读取正式 artifact/raw 并验证证据 |

---

## 5. 环境检查

### 5.1 检查 Git 分支

```bash
git branch --show-current
git status --short
```

期望：

```text
codex/kvforge-rl-vllm
```

正式 runner 要求工作区干净。原因不是形式主义：artifact 会记录实现 commit；如果你边改代码边跑，
之后无法知道结果对应哪一版实现。

### 5.2 检查两张 GPU

当前 shell 可能被 ADS 的 `LD_LIBRARY_PATH` 污染。可靠命令是：

```bash
env -u LD_LIBRARY_PATH nvidia-smi -L
```

应该看到两个 GPU。再检查是否有计算进程：

```bash
env -u LD_LIBRARY_PATH nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader
```

如果为空，表示当前没有 NVML 能看到的 compute process。如果有进程，不要立即杀掉；先确认它是否
属于你的任务。

### 5.3 检查 8269 端口

```bash
env -u LD_LIBRARY_PATH ss -ltnp 'sport = :8269'
```

只看到表头表示端口空闲。正式 runner 也会自己 bind 端口检查；如果端口被占用，它会在启动实验前
失败，而不是误连别人的服务。

### 5.4 检查 Python 和模型目录

```bash
python - <<'PY'
from pathlib import Path
import torch

model = Path("../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/")
print("python torch:", torch.__version__)
print("cuda devices:", torch.cuda.device_count())
print("model cache exists:", model.is_dir())
PY
```

期望：CUDA device count 为 2，模型缓存存在。

### 5.5 检查 vLLM 隔离环境

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import torch
import vllm

print("torch:", torch.__version__)
print("vllm:", vllm.__version__)
print("cuda devices:", torch.cuda.device_count())
PY
```

本项目用当前 Python 运行编排和 Trainer，用 `.venv-vllm` 中的 `vllm` executable 启动推理。Runner
会移除 `LD_LIBRARY_PATH`，避免 ADS 动态库污染。

---

## 6. 逐项阅读 Serving 配置

打开：

```bash
sed -n '1,220p' configs/serve/qwen_g09_tp2_colocate.yaml
```

关键字段：

```yaml
serve:
  parallel_mode: tp
  tensor_parallel_size: 2
  data_parallel_size: 1
  cuda_devices: [0, 1]
```

含义：一个模型实例分成两个 TP worker；不是两个完整副本。

```yaml
  gpu_memory_utilization: 0.10
```

这是 vLLM 允许用于 model/KV 规划的比例。G09 使用小模型和短 context，只需要较小比例；实验重点是
生命周期，不是把 KV Cache 填满。

```yaml
  enable_sleep_mode: true
  enable_dev_endpoints: true
```

Sleep API 属于本地开发控制面，不应暴露到公网。`enable_dev_endpoints` 让本机实验能调用
`/pause`、`/sleep`、`/wake_up`、`/collective_rpc`。

```yaml
  worker_extension_cls: kvforge.rl.vllm_worker_extension.KVForgeWorkerExtension
```

它把只读 hash 方法注入每个物理 worker。RPC 只返回 digest 和元数据，不把完整模型 tensor 经 HTTP
传回父进程。

```yaml
  disable_custom_all_reduce: true
  nccl_p2p_disable: true
```

这是当前双 Blackwell 主机经过 M0 实测后的稳定回退。它不表示所有机器都应该关闭 P2P；换机器要
重新测 NCCL。

```yaml
  port: 8269
```

正式 runner 会检查此端口在每轮开始前为空、每轮结束后已释放。

---

## 7. 逐项阅读 Training 配置

```bash
sed -n '1,240p' configs/train/qwen_g09_fsdp2_colocate.yaml
```

核心字段：

```yaml
train:
  algorithm: sft
  mode: fsdp2
  max_steps: 2
```

本实验使用两步 SFT。两步足以证明：

- 两 rank 初始化；
- forward/backward/optimizer 都执行；
- FSDP collective 存在；
- checkpoint 能写出；
- step timeline 可验证。

它不试图用两步证明模型质量改善。

```yaml
  bf16: true
  fused_adamw: true
  activation_checkpointing: true
```

含义：BF16 混合精度、fused AdamW、activation checkpointing 都启用。

```yaml
  lora_enabled: true
  lora_rank: 8
  lora_alpha: 16
  lora_targets: [q_proj, v_proj]
```

Base 权重冻结，只训练 attention 的 q/v LoRA。FSDP2 仍对模型层执行 sharding；Profiler 会捕获
all-gather、reduce-scatter 等通信。

```yaml
  profiler_enabled: true
  profiler_steps: 2
```

两步都进入 Profiler。每个 rank 分别写 trace 和 summary。

```yaml
  nccl_p2p_disable: true
```

与 Serving 配置一样，这是当前主机稳定路径。

---

## 8. Runner 如何防止“看起来通过”

### 8.1 clean commit 门

Runner 先调用 `capture_experiment_provenance()`。如果 `git status --porcelain` 非空，直接停止。

### 8.2 fresh server 门

每个 repeat 都创建一个新的 supervisor。上一轮关闭后必须确认端口释放，下一轮开始前再次 bind。

### 8.3 两个 TP shard 门

`receiver_hashes()` 必须返回两个 worker；device 必须唯一。每条记录必须包含：

```text
sha256
parameter_tensors
bytes
device
```

### 8.4 Sleep 状态门

调用 Sleep 后必须看到：

```json
{"is_sleeping": true}
```

Wake 后必须看到 `false`。

### 8.5 显存门

两个 GPU 都必须满足：

```text
ready mean - sleeping mean > 128 MiB
FSDP peak - sleeping mean > 128 MiB
```

128 MiB 是“确实发生 allocation 交接”的最低安全门，不是预期收益。正式值远高于门槛。

### 8.6 FSDP2 门

Trainer 必须同时满足：

```text
mode == fsdp2
world_size == 2
fully_shard API 报告正确
rank devices == {cuda:0, cuda:1}
rank trainable hash match == true
两个 rank 的 NCCL device time > 0
```

### 8.7 Step timeline 门

两步起止必须严格位于 FSDP2 phase 内，时间必须向前，两个 step 不能重叠。

### 8.8 模型身份与行为双门

生命周期前后同时比较：

- 组合 TP shard hash；
- 固定 prompt 的 text；
- 固定 prompt 的 token ids。

三个门任何一个失败，repeat 都失败。

---

## 9. 先运行不需要 GPU 的测试

```bash
python -m pytest -q \
  tests/unit/test_colocate_observability.py \
  tests/unit/test_rl_weight_sync.py \
  tests/unit/test_train_config.py
```

这些测试验证：

- TP worker 组合 hash 与 RPC 顺序无关；
- 任意 shard 改变会改变组合 hash；
- 重复 device 或非法 SHA256 会失败；
- timeline 不会偷偷排序掩盖错误；
- TP=2 不会被旧的“worker hash 必须相同”规则误判；
- G09 两份 YAML 能被 typed config 正确加载。

单元测试不能证明 GPU 运行成功。它只证明纯逻辑不变量。

---

## 10. 正式运行

正式运行前再次确认：

```bash
git status --short
```

必须没有输出。

运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g09_colocate.py --repeats 3
```

关键参数：

- `env -u LD_LIBRARY_PATH`：从命令环境移除 ADS 动态库路径；
- `--repeats 3`：三次 fresh-server；少于三次时即使每次通过，总 artifact 也不会正式通过。

预期进度：

```text
G09 starting fresh repeat 1/3
G09 repeat 1: pass=True failures=[]
G09 starting fresh repeat 2/3
G09 repeat 2: pass=True failures=[]
G09 starting fresh repeat 3/3
G09 repeat 3: pass=True failures=[]
G09 complete: pass=True failures=0 artifact=.../g09_fsdp2_tp2_colocate.json
```

不要只看最后一行。若任一 repeat 有 failures，先读该 repeat 的 raw，而不是手工把总 artifact 改成
`true`。

---

## 11. 用最基础的 Python 阅读总 artifact

不依赖 `jq`：

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("artifacts/g09_fsdp2_tp2_colocate.json")
result = json.loads(path.read_text())

print("pass:", result["pass"])
print("commit:", result["implementation_commit"])
print("repeats:", len(result["records"]))
print("failures:", result["validation_failures"])
PY
```

期望：`pass=True`、3 个 records、failures 为空。

### 11.1 读取控制面延迟

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

for name in ("sleep_latency_s", "wake_latency_s", "trainer_wall_s"):
    stats = x["aggregate_metrics"][name]
    print(name)
    print("  n:", stats["n"])
    print("  mean:", stats["mean"])
    print("  std:", stats["std_population"])
    print("  ci95 half width:", stats["ci95_half_width"])
PY
```

正式实测均值约为：

```text
sleep  0.370 s
wake   0.058 s
trainer subprocess 16.181 s
```

### 11.2 读取每张卡的显存

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

for record in x["records"]:
    print("repeat", record["repetition"])
    for gpu, row in record["memory_evidence"]["by_gpu"].items():
        released = row["vllm_sleep_released_bytes"] / 1024**3
        peak = row["fsdp2_peak_observed_bytes"] / 1024**3
        print(f"  GPU {gpu}: released={released:.2f} GiB, FSDP peak={peak:.2f} GiB")
PY
```

注意单位：artifact 保存 bytes；除以 `1024**3` 才是 GiB。

---

## 12. 阅读 phase timeline

第一轮 timeline：

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

for event in x["records"][0]["timeline"]:
    print(f"{event['monotonic_offset_s']:8.3f}s  {event['phase']}")
PY
```

顺序必须是：

```text
server_starting
vllm_ready_before
vllm_sleeping
fsdp2_active
fsdp2_complete
vllm_waking
vllm_ready_after
complete
```

为什么用 monotonic clock，而不是墙上时间？

- 墙上时间可能被 NTP 调整；
- monotonic clock 只向前；
- 适合计算持续时间和跨父/子进程对齐。

绝对 monotonic 数值没有跨机器意义；同一次实验内的差值才有意义。

---

## 13. 阅读 optimizer step timeline

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

record = x["records"][0]
for step in record["step_timeline"]:
    print(
        "step", step["step"],
        "start", step["start_offset_s"],
        "end", step["end_offset_s"],
        "loss", step["loss"],
    )
PY
```

第一轮正式值大致为：

```text
step 1: 26.906s → 27.218s, loss 1.70709
step 2: 27.218s → 27.406s, loss 1.33426
```

`step_time_s` 主要是 forward + backward + optimizer。`end-start` 还可能包含 Python、collective
统计和记录开销，所以两者不必逐纳秒相等。

---

## 14. 验证 FSDP2 不是“两个单卡进程”

### 14.1 读 runtime report

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))
t = x["records"][0]["training"]

print("mode:", t["mode"])
print("world size:", t["world_size"])
print("FSDP2:", t["fsdp2"])
print("rank hash match:", t["rank_trainable_parameter_hash_match"])
for rank in t["rank_runtimes"]:
    print(rank["rank"], rank["device"], rank["peak_reserved_bytes"])
PY
```

### 14.2 读 NCCL Profiler

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

for rank in x["records"][0]["training"]["rank_runtimes"]:
    profiler = rank["profiler"]
    print("rank", rank["rank"])
    print("communication device time us:", profiler["communication_self_device_time_us"])
    for op in profiler["top_operators"]:
        if "nccl" in op["key"].lower():
            print(" ", op["key"], "count=", op["count"])
PY
```

你应看到 AllGather、ReduceScatter 或 AllReduce 的 NCCL operator。FSDP forward/backward 需要真实
collective；只有 world size 字段而没有 NCCL 证据还不够强。

---

## 15. 理解 TP shard hash

### 15.1 为什么不能要求两个 worker hash 相同

TP=2 把参数分片，所以：

```text
hash(shard 0) != hash(shard 1)
```

这是正常现象。

旧的“所有 worker hash 必须相同”只适用于：

- TP=1；
- 两个完整 replica 且参数相同。

### 15.2 组合 hash 如何得到

每条 worker 记录先规范化：

```json
{
  "device": "0",
  "sha256": "...",
  "parameter_tensors": 170,
  "bytes": 494076672
}
```

按 device/hash 排序，编码成无多余空白的 canonical JSON，再做 SHA256。

这样保证：

- RPC 返回顺序不同，组合 hash 不变；
- 任一 shard 改变，组合 hash 改变；
- device 重复直接失败；
- tensor 数或字节数异常也进入 identity。

### 15.3 自己查看

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))

for record in x["records"]:
    before = record["tp_identity_before"]
    after = record["tp_identity_after"]
    print("repeat", record["repetition"])
    print(" combined before:", before["combined_sha256"])
    print(" combined after: ", after["combined_sha256"])
    print(" exact:", record["tp_identity_exact"])
    for worker in before["workers"]:
        print("  device", worker["device"], worker["sha256"])
PY
```

正式三轮的组合 hash 相同；每轮内部两个 shard hash 不同。

---

## 16. 为什么还要比较 token ids

Hash 证明参数 identity，但端到端推理还涉及：

- tokenizer；
- sampler；
- KV Cache；
- TP collective；
- API 路径。

因此 runner 使用：

```text
固定 prompt
temperature = 0
top_p = 1
seed = 20260716
max_tokens = 16
return_token_ids = true
```

查看：

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g09_fsdp2_tp2_colocate.json"))
r = x["records"][0]

print("before text:", repr(r["probe_before"]["text"]))
print("after text: ", repr(r["probe_after"]["text"]))
print("before ids:", r["probe_before"]["token_ids"])
print("after ids: ", r["probe_after"]["token_ids"])
print("text exact:", r["probe_text_exact"])
print("ids exact:", r["probe_token_ids_exact"])
PY
```

固定生成不是质量评测；它是生命周期一致性探针。

---

## 17. 阅读原始 NVML samples

第一轮文件：

```text
benchmarks/raw/g09_colocate/ebc8635b8fe3/repeat-1/nvml-samples.json
```

看前两条：

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("benchmarks/raw/g09_colocate/ebc8635b8fe3/repeat-1/nvml-samples.json")
rows = json.loads(path.read_text())
for row in rows[:2]:
    print(row)
print("sample rows:", len(rows))
PY
```

每个时间点会有 GPU 0 和 GPU 1 两条记录。主要字段：

| 字段 | 含义 |
| --- | --- |
| `monotonic_offset_s` | 相对本轮 monitor anchor 的秒数 |
| `gpu_index` | 物理 GPU 编号 |
| `uuid` | 防止仅凭编号混淆设备 |
| `memory_used_bytes` | NVML 看到的全卡已用显存 |
| `memory_total_bytes` | 全卡总显存 |
| `gpu_utilization_percent` | 采样窗口内 GPU 利用率 |
| `memory_utilization_percent` | 显存读写利用率 |
| `power_watts` | 瞬时功率 |

### 17.1 NVML 与 PyTorch peak 为什么不一样

NVML 统计整张物理卡上所有进程和 CUDA context；PyTorch `max_memory_reserved` 只统计当前进程的
caching allocator。vLLM worker、CUDA context、NCCL workspace 都可能只体现在 NVML。

所以正确解释是：

```text
NVML → 物理 phase 总显存
PyTorch peak → Trainer allocator 内部峰值
```

不要把两者数值不相等误判为采样错误。

---

## 18. 运行 artifact 正确性测试

正式结果生成后：

```bash
python -m pytest -q tests/correctness/test_g09_artifact.py
```

它会重新检查：

1. 实现 commit 和 clean provenance；
2. 三轮 raw 文件都存在；
3. raw SHA256 与 artifact 一致；
4. 两个 TP shard 的前后 identity；
5. text/token ids 前后一致；
6. 两张卡的 Sleep 释放和 FSDP peak；
7. FSDP2 world size、rank device、NCCL Profiler；
8. phase 与 step timeline；
9. Level-2 失败证据仍然存在且仍是失败。

为什么测试负实验？因为后续维护者可能只想让测试变绿，把失败文件删除或改成成功。负实验测试保证
这个重要边界不会被“平滑掉”。

---

## 19. 常见故障与定位顺序

### 19.1 `formal G09 runs require a clean implementation commit`

含义：工作区有未提交文件。

检查：

```bash
git status --short
```

不要用 `git reset --hard` 清理。先判断文件是：

- 你的代码修改；
- 上一次生成的 artifact；
- 无关工作；
- 应提交还是应保留。

正式证据必须绑定 commit，但不允许因此误删用户工作。

### 19.2 `8269 is already in use`

检查监听者：

```bash
env -u LD_LIBRARY_PATH ss -ltnp 'sport = :8269'
```

再看命令：

```bash
ps -fp REPLACE_ME_PID
```

只有确认它是你上一次 G09 残留进程后才能终止。不能按端口盲杀其他人的服务。

### 19.3 `Address already in use` 但 health 能成功

这通常表示健康检查连到了旧服务。当前 runner 已做三层防护：

- 启动前 bind；
- readiness 后确认当前 supervisor 存活；
- 结束后等待端口释放。

如果仍发生，保留 supervisor/engine log，并检查 PID 和启动时间。

### 19.4 `NCCL ... timeout`

当前配置已设置：

```text
NCCL_P2P_DISABLE=1
disable_custom_all_reduce=true
```

确认 Trainer 日志中的 environment 也记录 `nccl_p2p_disable: "1"`。如果你改配置打开 P2P，应先
重新运行 M0 NCCL 基线，不能直接把超时归咎于 FSDP2。

### 19.5 FSDP2 Trainer OOM

定位顺序：

1. 查看 phase timeline，确认 vLLM 已进入 sleeping；
2. 查看 `/is_sleeping`；
3. 查看 `phase-statistics.json` 中 Sleep 是否释放显存；
4. 查看是否有其他 GPU 进程；
5. 再考虑降低 max sequence、batch 或关闭额外进程。

不要一开始就把 TP 改成单卡；那会绕开 G09 的双卡目标。

### 19.6 Wake 后输出是 `!!!!!!!!!!!!!!!!`

首先检查 `methodology.sleep_level`。如果是 2，说明缺少权重 reload/transfer。不要调整 seed 或
temperature 掩盖问题。

检查负实验：

```bash
python -m json.tool artifacts/g09_level2_discard_failure.json | less
```

### 19.7 TP worker hash 不一致

这里有两种“不一致”：

```text
同一时刻 shard 0 != shard 1        → TP 正常
生命周期前后 combined hash 不相同  → 失败
```

不要错误要求两个 shard 相同；应比较规范组合 identity 的 before/after。

### 19.8 `LD_LIBRARY_PATH` 导致 OpenSSL/flatpak/system tool 错误

使用：

```bash
env -u LD_LIBRARY_PATH YOUR_COMMAND
```

Runner 会对子进程清理该变量。不要永久删除 ADS 安装；这是当前 shell 的动态库优先级问题。

### 19.9 NVML 某个 phase 没有样本

可能原因：

- phase 短于 0.1 秒且立刻切换；
- monitor thread 初始化失败；
- 人工中断；
- pynvml 版本或权限问题。

正式关键 phase 在切换后有稳定等待窗口。缺样本应失败，不能用相邻 phase 的样本替代。

---

## 20. 怎样安全地做一次 smoke，而不冒充正式结果

你可以运行：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g09_colocate.py --repeats 1
```

单次 repeat 若功能正确，record 可能 `pass=True`；但总 artifact 会因为 `repeats < 3` 而
`pass=False`。这是有意设计：smoke 用于排查环境，不用于正式统计。

正式报告只能引用三轮结果。

---

## 21. 结果记录模板

每次换机器或改模型，请复制下面模板：

```text
日期：
Git commit：
分支：
主机名：
GPU 型号/显存：
GPU UUID：
PyTorch/CUDA/NCCL：
vLLM：
模型：
模型 dtype：
TP size：
FSDP world size：
Sleep level：
是否有 CPU 权重备份：
重复次数：
NVML interval：

每轮：
- vLLM startup：
- sleep latency：
- GPU0 release：
- GPU1 release：
- trainer wall：
- GPU0 FSDP peak：
- GPU1 FSDP peak：
- wake latency：
- TP combined hash exact：
- text exact：
- token ids exact：
- rank hash match：
- NCCL device time/rank：
- validation failures：

总体结论：
不能外推的范围：
原始证据目录：
```

不要只抄均值；保留每轮值和失败原因。

---

## 22. 小练习

### 练习 1：手算显存释放

从某轮取：

```text
vllm_ready_mean_bytes
vllm_sleeping_mean_bytes
```

计算：

```text
released = ready - sleeping
released_GiB = released / 1024^3
```

与 artifact 的 `vllm_sleep_released_bytes` 对比。

### 练习 2：解释两个 peak

比较同一轮：

- `fsdp2_peak_observed_bytes`；
- `training.rank_runtimes[*].peak_reserved_bytes`。

写出为什么前者更大。答案应提到 NVML 全卡视角与 PyTorch 单进程 allocator 视角。

### 练习 3：证明 TP shard 顺序不影响 identity

阅读 `tests/unit/test_colocate_observability.py`，解释为什么反转两个 worker 记录后组合 hash 不变。

### 练习 4：证明 Level 2 失败不是随机生成

从失败 artifact 同时比较：

- before/after combined hash；
- 两个 worker shard hash；
- token ids；
- text。

说明为什么四类证据共同指向权重丢失。

### 练习 5：识别方法学边界

回答：G09 能否证明“FSDP2 GRPO 已完成”？

正确答案：不能。G09 的 Trainer 是 SFT，它证明双卡 FSDP2 生命周期复用；GRPO、权重更新和同步由
其他实验验证。把它称为 FSDP2 GRPO 会越过证据边界。

---

## 23. 自测问题

1. TP=2 时为什么两个 worker 的参数 hash 应该不同？
2. 组合 hash 为什么必须先规范排序？
3. Level 1 为什么 Sleep 比 Wake 可能更慢？
4. Level 2 为什么不能只调用 Wake 后继续推理？
5. `HTTP 200` 为什么不足以证明模型正确？
6. 为什么同时需要 hash 和 token exact？
7. NVML 与 `torch.cuda.max_memory_reserved` 的统计范围有什么不同？
8. 如何证明 Trainer 使用了真实 NCCL collective？
9. 为什么 step timeline 要使用 monotonic clock？
10. 为什么正式 run 必须绑定 clean commit？
11. stale port 为什么会让 health check 产生假成功？
12. 单轮 smoke 为什么不能进入正式报告？

如果不能独立回答，回到相应章节并实际读取 artifact。

---

## 24. 最终验收清单

你完成本章后，应能逐项勾选：

- [ ] 我能解释 TP2 与 FSDP2 的分片对象不同。
- [ ] 我能画出 vLLM Ready/Sleep、FSDP2、Wake 的时间线。
- [ ] 我知道 Level 1 有 CPU 权重备份，Level 2 没有。
- [ ] 我能从配置确认 vLLM 使用物理 GPU 0/1 和 TP=2。
- [ ] 我能从 trainer result 确认 world size 2 和 fully_shard API。
- [ ] 我能找到两个 rank 的 NCCL Profiler operator。
- [ ] 我能从 NVML raw 算出每张卡的 Sleep 释放和 FSDP peak。
- [ ] 我能验证两步 optimizer step 位于 FSDP2 phase 内。
- [ ] 我能解释两个 TP shard hash 不同为何正常。
- [ ] 我能验证 lifecycle 前后组合 hash 相同。
- [ ] 我能验证 text/token ids exact。
- [ ] 我能定位并解释 level-2 负实验。
- [ ] 我能运行 artifact correctness test。
- [ ] 我不会把本章 SFT lifecycle 误报为 FSDP2 GRPO。
- [ ] 我能说出当前结果不能外推到 20B–70B 模型。

全部做到，才算真正掌握 G09，而不是只会运行脚本。

---

## 25. 证据索引

正式总证据：

```text
artifacts/g09_fsdp2_tp2_colocate.json
reports/g09_dual_gpu_colocate_report.md
```

正式 raw：

```text
benchmarks/raw/g09_colocate/ebc8635b8fe3/
```

负实验：

```text
artifacts/g09_level2_discard_failure.json
benchmarks/raw/g09_colocate/0938cdbcb8a1/repeat-1/
```

代码：

```text
scripts/run_g09_colocate.py
kvforge/observability/colocate.py
kvforge/rl/weight_sync.py
kvforge/rl/vllm_worker_extension.py
kvforge/train/sft.py
```

测试：

```text
tests/unit/test_colocate_observability.py
tests/unit/test_rl_weight_sync.py
tests/correctness/test_g09_artifact.py
```

下一章将进入 G20：从本机真实模型、checkpoint 字节、GPU 可用显存和加载结果建立“单卡可放、单卡
不可放、TP2 可放或仍被环境阻塞”的多模型规模边界。G09 只证明同卡 phase reuse；模型规模结论必须
由 G20 的独立容量证据给出。
