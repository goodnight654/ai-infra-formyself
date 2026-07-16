# 从零建立 0.5B–70B 模型容量与放置策略

本章对应 `RL_VLLM.md` 的 G20。它解决一个看似简单、实际最容易被误报的问题：

> 一台有两张 96GB 级 GPU 的机器，什么模型能单卡放下，什么时候应使用 DP2、TP2 或量化？

你会学会区分：

1. checkpoint 真实字节与模型名字里的 `B`；
2. 纯权重数学下界与真实 runtime 占用；
3. “下界没排除”与“已经实测可放”；
4. Single、DP2、TP2 的不同目标；
5. BF16、FP8/INT8、INT4 的最低 payload；
6. 没有 checkpoint 时怎样写可信的环境 blocker；
7. 怎样读取本项目 12 次 fresh-server 实测和 7B–70B 六档矩阵。

本章面向没有模型容量规划经验的读者。请按顺序阅读，不要直接跳到最终表格；真正重要的是你能判断
每一行属于实测、数学证明还是阻塞。

---

## 1. 最终产物

正式运行会生成：

```text
artifacts/g20_model_scale_strategy.json
benchmarks/raw/g20_model_scale/<implementation-commit>/
reports/g20_model_scale_strategy_report.md
```

以及两类测试：

```text
tests/unit/test_scale_strategy.py
tests/correctness/test_g20_artifact.py
```

正式矩阵包含：

```text
Qwen2.5-0.5B × Single × 3 fresh runs
Qwen2.5-0.5B × TP2    × 3 fresh runs
Qwen2.5-1.5B × Single × 3 fresh runs
Qwen2.5-1.5B × TP2    × 3 fresh runs
```

再加六个名义容量档：

```text
7B, 14B, 20B, 40B, 60B, 70B
```

六档会给出 BF16/8-bit/4-bit 纯权重下界，但因为本机没有对应 checkpoint，runtime 状态均明确写成
`blocked_missing_checkpoint`。

---

## 2. 第一原则：先问“证据是哪一种”

容量结论按强度分三类。

### 2.1 真实运行证据

条件：

- checkpoint 完整存在；
- config/tokenizer/weights 都可读取；
- 当前 vLLM 真正启动；
- GPU 上出现 worker；
- 完成一次 generation；
- 关闭后 GPU process 清空；
- 日志和版本被保存。

这种证据可以说：

```text
这个具体 checkpoint 在这个 commit、运行时、配置和主机上能加载生成。
```

不能自动说：

```text
所有同参数量模型都能跑。
任意上下文和并发都能跑。
性能一定更好。
```

### 2.2 数学不可能证明

如果最乐观的纯权重 payload 已经超过物理显存，那么不需要真的制造 OOM，也能严格证明不可能。

例如 60B BF16：

```text
60,000,000,000 parameters × 16 bits / 8
= 120,000,000,000 bytes
= 111.76 GiB
```

当前单卡物理总显存是 95.59 GiB。即使完全没有 KV、workspace、allocator 和 context，权重本身也
放不下，所以 BF16 Single 必然不适配。

### 2.3 环境阻塞证据

如果本地没有 checkpoint，正确写法是：

```text
runtime_status = blocked_missing_checkpoint
performance_status = not_run
kv_capacity_status = unknown_without_model_architecture
```

并记录：

- 搜了哪些 cache root；
- 实际发现了哪些 repo；
- 是否访问网络；
- 缺少什么；
- 怎样解除 blocker。

这不是“失败偷懒”，而是防止理论值冒充实测。

---

## 3. `B` 到底是什么意思

模型名中的 `7B` 通常表示大约 70 亿参数，但：

- 有的模型实际参数不是整 7,000,000,000；
- tied embedding 可能影响独立存储量；
- MoE 总参数与 active 参数不同；
- checkpoint 可能量化；
- 某些 tensor 可能不同 dtype；
- shard 文件还包含 header/metadata。

因此，本地 checkpoint 使用 safetensors header 逐 tensor 统计真实 numel，不从 repo 名猜。

G20 名义 7B–70B 行只是容量边界输入，明确使用：

```text
7B  =  7,000,000,000
14B = 14,000,000,000
20B = 20,000,000,000
40B = 40,000,000,000
60B = 60,000,000,000
70B = 70,000,000,000
```

它们不对应某个具体 Hugging Face repo。

---

## 4. Byte、GB 与 GiB

这是容量计算中最常见的单位错误。

十进制：

```text
1 GB = 1,000,000,000 bytes
```

二进制：

```text
1 GiB = 1,073,741,824 bytes = 1024^3 bytes
```

模型参数的 `B` 是十进制 billion；显存报告和工程计算常用 GiB。因此：

```text
140,000,000,000 bytes / 1024^3 = 130.39 GiB
```

不是 140 GiB。

本项目 artifact 一律保存原始 bytes；报告展示时再换算 GiB，避免多次四舍五入。

---

## 5. 纯权重下界公式

通用公式：

```text
minimum_weight_bytes
= ceil(parameter_count × bits_per_parameter / 8)
```

### 5.1 BF16/FP16

每参数 16 bit，即 2 bytes：

```text
7B BF16 = 14,000,000,000 bytes = 13.04 GiB
70B BF16 = 140,000,000,000 bytes = 130.39 GiB
```

### 5.2 FP8/INT8

最低每参数 8 bit，即 1 byte：

```text
70B 8-bit floor = 70,000,000,000 bytes = 65.19 GiB
```

### 5.3 INT4

最低每参数 4 bit，即 0.5 byte。奇数参数需向上取整：

```text
70B 4-bit floor = 35,000,000,000 bytes = 32.60 GiB
```

### 5.4 为什么叫 floor

因为它排除了：

- quantization scale；
- zero point；
- group metadata；
- tensor padding/alignment；
- 未量化 layer；
- CUDA allocator；
- load staging buffer；
- NCCL workspace；
- KV Cache；
- activation；
- logits/sampler；
- graph/compile cache。

实际 runtime 只能比 floor 大，不可能比纯 payload 更小。

---

## 6. 单卡物理边界

正式运行通过 NVML 读到：

```text
per_gpu_total_bytes = 102,641,958,912
per_gpu_total_gib   = 95.5928
```

### 6.1 BF16 的绝对参数上限

```text
102,641,958,912 / 2
= 51,320,979,456 parameters
≈ 51.32B
```

超过约 51.32B 的 BF16 纯权重必然无法放入单卡物理总量。

### 6.2 90% operational budget

工程上不能把所有物理显存都给权重。若只允许 90%：

```text
operational bytes = floor(102,641,958,912 × 0.90)
                  = 92,377,763,020 bytes

BF16 parameters   ≈ 46.19B
```

这仍只包含纯权重。真实 40B 是否能放，要看 architecture、加载流程、KV 和配置，不能只看 40 < 46.19。

---

## 7. TP2 如何改变权重下界

理想均匀分片：

```text
TP2 weight floor per GPU = ceil(total_weight_floor / 2)
```

70B BF16：

```text
130.39 GiB / 2 = 65.19 GiB/GPU
```

它低于 95.59 GiB，所以没有被纯权重下界排除。但 TP2 还需要：

- 每层 collective；
- NCCL buffer；
- 可能的 padding；
- KV 分片规则；
- CUDA context；
- 加载临时峰值。

所以结论只能是：

```text
TP2 not_disqualified_by_floor_runtime_measurement_required
```

不能写成 `TP2 fits`。

---

## 8. Single、DP2 与 TP2 的目标不同

### 8.1 Single

```text
GPU 0：完整模型
GPU 1：空闲或用于其他任务
```

适合：

- 模型单卡可放；
- 低并发；
- 避免 TP 通信；
- 另一张卡留给 Trainer/其他服务。

### 8.2 DP2 独立副本

```text
GPU 0：完整模型 replica 0
GPU 1：完整模型 replica 1
```

适合：

- 每个完整模型单卡可放；
- 高并发总吞吐；
- 请求可以分到两个副本；
- 不想每层做 TP collective。

代价是两卡各保存一整份权重，单请求不会自动使用两卡算力。

### 8.3 TP2

```text
GPU 0：shard 0
GPU 1：shard 1
```

适合：

- 模型或 KV 单卡放不下；
- 单个请求必须跨卡；
- 可以接受层间通信。

如果模型单卡轻松可放，TP2 能启动并不等于 TP2 最优。

---

## 9. 本章文件结构

关键代码：

```text
kvforge/models/scale_strategy.py
scripts/run_g20_model_scale_matrix.py
```

四份真实运行配置：

```text
configs/serve/qwen_g20_05b_single.yaml
configs/serve/qwen_g20_05b_tp2.yaml
configs/serve/qwen_g20_15b_single.yaml
configs/serve/qwen_g20_15b_tp2.yaml
```

测试：

```text
tests/unit/test_scale_strategy.py
tests/correctness/test_g20_artifact.py
```

模块职责：

| 函数 | 用途 |
| --- | --- |
| `minimum_weight_bytes` | 计算 bit-packed 纯 payload 下界 |
| `capacity_floor_assessment` | 分别判断 Single/TP2 是否被物理下界排除 |
| `discover_local_hf_snapshots` | 离线扫描 config、weights、header、SHA256 |
| `build_nominal_scale_matrix` | 构造 7/14/20/40/60/70B 六档 blocker 与格式下界 |
| formal runner | 运行 12 个 fresh-server cell，保存 NVML/请求/日志 |

---

## 10. 环境检查

从项目目录开始：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

### 10.1 Git 必须干净

```bash
git branch --show-current
git status --short
```

正式 runner 要求分支为当前开发分支且 status 为空。若有文件，先理解来源，不要用 destructive Git
命令清理。

### 10.2 两张 GPU 与空闲状态

```bash
env -u LD_LIBRARY_PATH nvidia-smi -L
env -u LD_LIBRARY_PATH nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader
```

第二条正式运行前应为空。桌面显示可能占用少量显存，但通常不出现在 compute process 列表。

### 10.3 检查四个端口

```bash
for port in 8271 8272 8273 8274; do
  env -u LD_LIBRARY_PATH ss -ltnp "sport = :$port"
done
```

每个端口应只有表头。Runner 还会实际 bind，避免 health 误连旧服务。

### 10.4 检查两个 causal LM snapshot

```bash
test -f ../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors

test -f ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/model.safetensors
```

无输出且 exit code 0 表示存在。

---

## 11. 运行纯逻辑单元测试

```bash
python -m pytest -q tests/unit/test_scale_strategy.py
```

测试覆盖：

- 16/8/4-bit payload 计算；
- 奇数个 INT4 参数向上取整；
- 40B 不被 floor 排除但不宣布 fit；
- 60B BF16 Single 被严格排除；
- 60B BF16 TP2 未被 floor 排除但仍需 runtime；
- 六个 nominal tier 全部显式 blocker；
- 临时 Hugging Face cache 中完整/不完整 snapshot 的区分；
- safetensors header 的真实 parameter count。

这些测试不使用 GPU，也不能替代正式 load。

---

## 12. 离线扫描模型 cache

你可以只运行 inventory 逻辑：

```bash
python - <<'PY'
from pathlib import Path
from kvforge.models.scale_strategy import discover_local_hf_snapshots

result = discover_local_hf_snapshots((
    Path("../.cache/huggingface/hub"),
    Path.home() / ".cache/huggingface/hub",
))

print("network used:", result["network_access_used"])
print("complete snapshots:", result["complete_checkpoint_count"])
print("causal LMs:", result["complete_causal_lm_count"])
for row in result["records"]:
    print(row.get("repo_id"), row["status"], row.get("parameter_count"))
PY
```

正式机器结果：4 个完整 snapshot，其中 2 个 causal LM、2 个 BGE embedding model。

### 12.1 为什么扫描 BGE 但不跑 generation

BGE 的 architecture 是 BERT embedding，不是 `ForCausalLM`。它是真实模型，但不属于本章
OpenAI completion/vLLM causal generation 矩阵。

Inventory 保留它，证明扫描没有只挑想看的目录；runtime matrix 通过 `is_causal_lm` 正确筛选。

### 12.2 Symlink 与真实字节

Hugging Face snapshot 文件通常是指向 `blobs/` 的 symlink。`Path.stat()` 会跟随 symlink，得到真实
blob 大小；SHA256 也读取真实内容。不要用 symlink 自身 52/76 bytes 当作模型大小。

---

## 13. 逐项阅读配置

### 13.1 0.5B Single

```bash
sed -n '1,220p' configs/serve/qwen_g20_05b_single.yaml
```

关键字段：

```yaml
parallel_mode: single
tensor_parallel_size: 1
cuda_devices: [0]
gpu_memory_utilization: 0.10
max_model_len: 128
port: 8271
```

只使用 GPU 0。GPU 1 在 ready snapshot 中不应出现 compute process。

### 13.2 0.5B TP2

```yaml
parallel_mode: tp
tensor_parallel_size: 2
cuda_devices: [0, 1]
disable_custom_all_reduce: true
nccl_p2p_disable: true
port: 8272
```

两个 GPU 都必须出现 vLLM worker。

### 13.3 1.5B 路径

1.5B 在用户 cache：

```yaml
path: ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/...
```

Config loader 使用 `expanduser()` 展开 `~`。这比把 3GB checkpoint 复制进 Git 仓库更合理。

### 13.4 为什么 max context 只有 128

G20 首先验证权重放置与加载边界，不做长上下文容量压力。短 context 减少 KV 混杂；模型-specific
KV bytes/token 仍从 config 计算并记录。长 context/并发需要另一个明确 workload。

---

## 14. 正式运行 12 个 cell

确保 worktree 干净后：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g20_model_scale_matrix.py --repeats 3
```

预期输出结构：

```text
G20 qwen2.5-0.5b single repeat 1/3
  pass=True failures=[]
...
G20 qwen2.5-1.5b tp2 repeat 3/3
  pass=True failures=[]
G20 complete: pass=True failures=0 artifact=.../g20_model_scale_strategy.json
```

每个 cell 都启动新的 server，不复用前一轮 CUDA context 或 KV state。

### 14.1 Runner 的清理门

每次开始：

- 端口必须空闲；
- 两张 GPU compute process 必须为空。

服务 ready：

- selected GPU 必须有 compute process；
- selected GPU memory 增量必须大于 512 MiB；
- Single 模式下 unselected GPU 不得出现 compute process。

每次结束：

- supervisor 退出；
- 端口释放；
- 两张 GPU compute process 清空；
- engine log 复制到 cell raw 目录。

---

## 15. 阅读总 artifact

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g20_model_scale_strategy.json"))

print("pass:", x["pass"])
print("commit:", x["implementation_commit"])
print("runtime cells:", len(x["local_runtime_records"]))
print("blocked tiers:", len(x["nominal_7b_70b_strategy"]))
print("failures:", x["validation_failures"])
PY
```

期望：12 个 runtime cells、6 个 blocked tiers、failure 为空。

### 15.1 为什么 blocked tier 仍能总 pass

因为验收规则明确允许“逐档实测或明确环境阻塞”。总 pass 的前提不是把 blocked 伪装成成功，而是：

- 所有本地可运行项成功；
- 至少一个 real Single fit；
- 至少一个严格 Single non-fit；
- 六个未运行 tier 都有具体 blocker；
- 没有任何虚构 performance/KV 数字。

---

## 16. 读取本地模型真实参数

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g20_model_scale_strategy.json"))

for row in x["local_model_strategy"]:
    print(row["model_key"])
    print("  status:", row["status"])
    print("  parameters:", f"{row['parameter_count']:,}")
    print("  weight bytes:", f"{row['weight_bytes_on_disk']:,}")
    print("  BF16 KV bytes/token:", row["kv_bf16_bytes_per_token"])
PY
```

正式值：

| 模型 | 真实参数 | Weight bytes | BF16 KV bytes/token |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B | 494,032,768 | 988,097,824 | 12,288 |
| Qwen2.5-1.5B | 1,543,714,304 | 3,087,467,144 | 28,672 |

### 16.1 KV bytes/token 公式

标准 GQA/MHA KV：

```text
KV bytes/token
= 2 × layers × num_kv_heads × head_dim × bytes_per_element
```

前面的 2 表示 Key 和 Value。

0.5B：

```text
2 × 24 × 2 × 64 × 2 = 12,288 bytes/token
```

1.5B：

```text
2 × 28 × 2 × 128 × 2 = 28,672 bytes/token
```

参数量无法单独决定 KV；必须读取 layers、KV heads 和 head dim。

---

## 17. 阅读 12 次实测

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g20_model_scale_strategy.json"))

for row in x["local_runtime_aggregate"]:
    print(row["model_key"], row["mode"])
    print("  pass:", row["passes"], "/", row["repeats"])
    print("  startup mean:", row["startup_s"]["mean"])
    print("  probe mean:", row["probe_latency_s"]["mean"])
    print("  token exact:", row["token_ids_exact_across_repeats"])
PY
```

正式均值：

```text
0.5B Single startup 14.350s, probe 66.18ms
0.5B TP2    startup 18.688s, probe 118.61ms
1.5B Single startup 14.517s, probe 71.05ms
1.5B TP2    startup 18.687s, probe 129.19ms
```

### 17.1 能否据此宣布 Single 比 TP2 快

只能限定为：

```text
当前两模型、128 max context、并发 1、8-token deterministic probe 中，Single latency 更低。
```

不能宣布所有 workload 都如此。吞吐、长 prefill、高并发和更大模型需要完整 benchmark。

---

## 18. 阅读逐档容量矩阵

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g20_model_scale_strategy.json"))

for row in x["nominal_7b_70b_strategy"]:
    bf16 = row["capacity_floors"]["bf16"]
    print(row["tier_id"])
    print("  runtime:", row["runtime_status"])
    print("  BF16 GiB:", bf16["weight_payload_floor_bytes"] / 1024**3)
    print("  Single:", bf16["single"]["verdict"])
    print("  TP2:", bf16["tp2"]["verdict"])
PY
```

你应看到 7–40B 的 BF16 Single 是 `not_disqualified...`，60/70B 是
`proven_not_fit_by_weight_floor`。

### 18.1 这不是 51B 的精确 runtime 分界

51.32B 只是纯权重物理上限。实际分界受：

- model architecture；
- dtype；
- loader peak；
- max context；
- concurrency；
- KV dtype；
- graph/eager；
- quantization；
- vLLM 版本；
- allocator fragmentation。

影响，通常更低。

---

## 19. 检查 blocker 是否具体

```bash
python - <<'PY'
import json
x = json.load(open("artifacts/g20_model_scale_strategy.json"))

for row in x["nominal_7b_70b_strategy"]:
    print("\n", row["tier_id"])
    print("status:", row["runtime_status"])
    print("type:", row["blocker"]["type"])
    print("roots:")
    for root in row["blocker"]["searched_cache_roots"]:
        print(" -", root)
    print("repos:", row["blocker"]["discovered_repo_ids"])
    print("performance:", row["performance_status"])
PY
```

一个好的 blocker 不能只写“没跑”，还要让下一位维护者知道去哪找、缺什么、已经发现了什么。

---

## 20. Quantization：能算下界，不等于能加载

### 20.1 FP8/INT8

70B 8-bit floor 65.19 GiB，小于单卡 95.59 GiB。但实际 FP8 checkpoint 可能有：

- per-tensor/per-channel/per-block scales；
- 部分 BF16 weights；
- alignment；
- FP8 kernel workspace；
- architecture-specific requirements。

### 20.2 AWQ/GPTQ INT4

70B 4-bit floor 32.60 GiB。AWQ/GPTQ 还需要 group scales/zeros，且 vLLM 必须支持 checkpoint 声明的
quant method、bits、group size 和 architecture。

### 20.3 正确验证顺序

```text
checkpoint config 声明格式
  → 文件完整
  → runtime 注册该 quant method
  → GPU compute capability 支持
  → architecture 支持
  → 真实 load smoke
  → generation quality
  → context/KV/throughput benchmark
```

不能只把 `parameter_count × 0.5` 当作 AWQ 实测占用。

---

## 21. 从目标选择放置

### 21.1 模型单卡可放、低并发

优先 Single：

- 少一层通信；
- 启动简单；
- GPU 1 可给 Trainer 或另一个服务。

### 21.2 模型单卡可放、高并发吞吐

比较 DP2 和 TP2：

- DP2 两个独立副本，提高并行请求容量；
- TP2 一个副本跨两卡，单请求通信更多；
- 公共前缀路由、队列和 KV 局部性会影响 DP2。

不能只按模型大小决定，还需要 workload。

### 21.3 模型 BF16 单卡被严格排除

候选：

- TP2；
- 量化 Single；
- 量化 TP2；
- 更多/更大 GPU；
- CPU/disk offload。

然后逐项真实验证。

### 21.4 模型 checkpoint 不存在

状态保持 blocked。不要创建只有 config 没有 weights 的假 snapshot，再把“missing weight error”解释为
模型不适配。

---

## 22. 阅读原始 cell

例：1.5B Single 第一轮：

```text
benchmarks/raw/g20_model_scale/d5b914f6cd91/
  qwen2.5-1.5b/single/repeat-1/
```

查看结构：

```bash
find benchmarks/raw/g20_model_scale/d5b914f6cd91/qwen2.5-1.5b/single/repeat-1 \
  -maxdepth 1 -type f -printf '%f %s bytes\n'
```

读取 record：

```bash
python -m json.tool \
  benchmarks/raw/g20_model_scale/d5b914f6cd91/qwen2.5-1.5b/single/repeat-1/record.json \
  | less
```

重点字段：

```text
config_sha256
model_path
startup_s
probe.text/token_ids
nvml.baseline
nvml.ready
nvml.after_shutdown
runtime_failure
validation_failures
```

### 22.1 为什么总 artifact 还有 record SHA256

总 artifact 保存每个 raw `record.json` 的 SHA256。正确性测试会重新计算；如果 raw 被修改，总 artifact
不会继续悄悄通过。

---

## 23. 运行正式正确性测试

```bash
python -m pytest -q tests/correctness/test_g20_artifact.py
```

它验证：

1. artifact 绑定 clean implementation commit；
2. 两张 GPU 的型号、CC 和物理显存；
3. inventory 的两个 causal LM 真实参数/字节；
4. 12 个 cell 全部存在且无 runtime failure；
5. raw record/engine log SHA256；
6. 每次启动前后 compute process 清空；
7. 1.5B 三轮 Single 是 real fit；
8. 六档均明确 blocked，不存在虚假 runtime；
9. 60B BF16 floor 严格超过物理显存；
10. 70B 8/4-bit 行仍不声称 runtime fit。

测试不是简单地 `assert artifact["pass"]`。

---

## 24. 常见错误与排查

### 24.1 把文件大小当参数内存

压缩、量化、header 和 dtype 都会影响文件大小。应同时记录：

- safetensors parameter count；
- dtype elements；
- weight bytes on disk；
- runtime allocation。

四者不是同一个指标。

### 24.2 把 vLLM `gpu_memory_utilization` 当权重比例

它是引擎规划总预算，包含 KV/allocator 等。固定 0.10 时，小模型也可能预留接近同一预算，不能从
NVML ready 反推参数量。

### 24.3 看到 floor 可放就宣布 fit

错误：

```text
40B BF16 floor 74.5 GiB < 95.6 GiB，所以 40B 一定能跑。
```

正确：

```text
40B 没有被纯权重下界排除；必须用具体 checkpoint 和配置加载。
```

### 24.4 用 OOM 人为制造“不可放”证据

把 `gpu_memory_utilization` 调得极低让 0.5B OOM，只能证明配置预算太小，不证明模型超过物理显存。
G20 的 60B non-fit 使用物理总量与纯权重下界，不受人为预算影响。

### 24.5 把无权重 config 当 70B 模型

只有 `config.json` 没有 weight shards 的目录不是可运行 checkpoint。它的加载失败是缺文件，不是容量
OOM。Inventory 会标为 `incomplete_snapshot`。

### 24.6 端口已占用

```bash
env -u LD_LIBRARY_PATH ss -ltnp 'sport = :8271'
```

确认 PID 属于自己的旧 G20 后再终止。Runner 拒绝连接已占用端口。

### 24.7 GPU 有 compute process

```bash
env -u LD_LIBRARY_PATH nvidia-smi \
  --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader
```

先识别进程归属。正式 runner 不会在 foreign process 存在时继续，因为 NVML 证据会被混杂。

### 24.8 ADS `LD_LIBRARY_PATH` 污染

症状可能是 OpenSSL、flatpak、rpm 或系统工具报动态库版本错误。临时使用：

```bash
env -u LD_LIBRARY_PATH COMMAND
```

不要因此删除 ADS 安装。

### 24.9 TP2 timeout

当前主机使用：

```text
NCCL_P2P_DISABLE=1
disable_custom_all_reduce=true
```

这是 M0 实测回退。换机器应重新跑 NCCL，而不是默认复制性能结论。

### 24.10 1.5B path 不存在

正式 config 使用 `~/.cache/...`。检查当前用户 home 和 snapshot commit 是否一致。若模型在其他 cache，
应新增明确路径/config 并重新提交 implementation commit，不要创建悬空 symlink。

---

## 25. 如何解除 7B–70B blocker

假设获得一个 14B 本地 checkpoint。

### 第一步：检查完整性

必须至少有：

```text
config.json
tokenizer files
model.safetensors 或全部 shard
model.safetensors.index.json（多 shard 时）
```

### 第二步：运行 inventory

确认：

- status 是 `complete_local_checkpoint`；
- parameter_count 合理；
- weight SHA256 已保存；
- architecture 是 causal LM；
- quant method 与 dtype 正确。

### 第三步：建立短 context Single config

从：

```text
max_model_len: 128
gpu_memory_utilization: 保守但必须容纳权重
concurrency: 1
```

开始。若纯权重已超过预算，不要用极低 budget 产生无意义失败。

### 第四步：保存真实失败或成功

失败类型可能是：

- OOM；
- architecture unsupported；
- quant kernel unsupported；
- checkpoint mismatch；
- NCCL timeout。

每种失败代表不同边界，不能都写成“模型太大”。

### 第五步：运行 TP2

若 Single 失败且原因是容量，再用 TP2。确认两个 GPU 都有 worker，关闭后进程清空。

### 第六步：扩大 workload

Load 成功后，再分别增加：

- max context；
- concurrency；
- KV dtype；
- prefix cache；
- batch tokens。

不要一次改五个变量，否则无法知道边界来自哪里。

### 第七步：三次 fresh run

正式结论至少三次，并保存 mean/std/CI95 和每轮 raw。

---

## 26. 实验记录模板

```text
日期：
Git commit：
分支：
主机：
GPU 型号/UUID/总显存：
运行前 compute process：
vLLM/PyTorch/CUDA/NCCL：

Checkpoint：
Repo ID：
Snapshot commit：
Architecture：
Declared dtype/quant method：
真实 parameter count：
Weight files/bytes/SHA256：
KV bytes/token：

Config：
Mode：Single/DP2/TP2
GPU devices：
Max context：
GPU memory utilization：
KV dtype：
Concurrency：

重复次数：
Startup mean/std/CI95：
Probe latency mean/std/CI95：
Token/text consistency：
Ready NVML：
After-shutdown process cleanup：
Failures：

结论等级：
- real runtime verified / mathematical non-fit / blocked

允许声称：
不允许外推：
Raw path：
```

---

## 27. 小练习

### 练习 1：手算 20B BF16

计算 bytes 和 GiB，再与 artifact 比较。

答案：

```text
40,000,000,000 bytes
37.2529 GiB
```

### 练习 2：手算 70B TP2 BF16

```text
140,000,000,000 / 2 / 1024^3 = 65.19 GiB/GPU
```

说明为什么仍不能说 runtime fit。

### 练习 3：计算 1.5B 的 8K 单请求 KV

使用 `28,672 bytes/token`：

```text
28,672 × 8192 / 1024^2 = 224 MiB
```

这只是模型 KV tensor，不含 block metadata。

### 练习 4：比较 Single 与 TP2 probe

从 artifact 计算两个模型的 TP2/Single startup 与 probe latency 比。解释为什么这不是 throughput 比。

### 练习 5：找出 inventory 中非 causal 模型

读取 `local-checkpoint-inventory.json`，说明为何 BGE 不进入 completion matrix。

### 练习 6：验证 raw SHA256

任取一个 engine log：

```bash
sha256sum REPLACE_ME_LOG
```

与总 artifact 中 `engine_logs[*].sha256` 对比。

---

## 28. 自测问题

1. `B` 是十进制还是二进制？
2. 70B BF16 为什么是 130.39 GiB 而不是 140 GiB？
3. 纯权重 floor 低于显存能否证明 runtime fit？
4. floor 高于物理总显存为什么能严格证明 non-fit？
5. 为什么 40B BF16 本章仍然 blocked？
6. 为什么 60B BF16 Single 不需要实际 OOM 才能判定不适配？
7. TP2 如何改变权重下界？
8. 为什么 TP2 floor 可放仍需 checkpoint？
9. KV bytes/token 依赖哪些 architecture 字段？
10. `gpu_memory_utilization` 为什么不是权重比例？
11. AWQ/GPTQ 的实际字节为什么大于 4-bit floor？
12. DP2 与 TP2 分别复制/切分什么？
13. 为什么小模型 TP2 能加载却不一定值得使用？
14. 一个好 blocker 至少记录哪些信息？
15. 如何解除某一 tier 的 blocker？

---

## 29. 最终验收清单

- [ ] 我能区分真实运行、数学 non-fit 和环境 blocked。
- [ ] 我能正确换算 bytes/GB/GiB。
- [ ] 我能写出 bit-packed 纯权重下界公式。
- [ ] 我知道 floor 排除了哪些 overhead。
- [ ] 我能算出当前单卡 BF16 物理参数上限约 51.32B。
- [ ] 我知道 40B 未被 floor 排除但没有被实测证明。
- [ ] 我能解释 60B/70B BF16 Single 为何严格不适配。
- [ ] 我不会把 70B FP8/INT4 floor 当作实际可加载证据。
- [ ] 我能从 safetensors header 获取真实参数量。
- [ ] 我能区分 causal LM 和 embedding checkpoint。
- [ ] 我能运行 12-cell formal matrix。
- [ ] 我能读取 baseline/ready/after NVML。
- [ ] 我能验证 raw/log SHA256。
- [ ] 我能根据目标选择 Single/DP2/TP2 候选。
- [ ] 我能写出解除 7B–70B blocker 的完整步骤。

全部完成，才算掌握模型规模策略。

---

## 30. 证据索引

正式 artifact：

```text
artifacts/g20_model_scale_strategy.json
```

正式 raw：

```text
benchmarks/raw/g20_model_scale/d5b914f6cd91/
```

报告：

```text
reports/g20_model_scale_strategy_report.md
```

代码：

```text
kvforge/models/scale_strategy.py
scripts/run_g20_model_scale_matrix.py
```

测试：

```text
tests/unit/test_scale_strategy.py
tests/correctness/test_g20_artifact.py
```

下一章进入 G22：Policy Cache 的并发与崩溃 fault injection。模型容量决定“放在哪里”，Policy Cache
事务决定“更新时旧请求、新请求和缓存版本如何保持一致”。
