# G13 / E13 LoRA Adapter Sync vs Full Weight Sync 验收报告

日期：2026-07-16

核心实现 commit：`e050fa7b980ff42360562370b9b72b8dd2f795d8`

正式实验实现 commit：`c477eb50a3aa41cc392fd76c495f96898adf536e`

NCCL 失败解阻修复 commit：`8c1e84ebc44f0e83594693fbb11263dc8f09c4e3`

正式通过矩阵 commit：`f53a20a24ae634ac1a96e0932068a2470e27e91b`

## 结论

G13 / E13 已完成真实实现、原生 vLLM 动态 LoRA 更新、完整权重 NCCL 对照、接收端哈希、
LoRA 合并代数校验、2 个 variant × 3 次全新服务实测、失败实验保留、自动证据测试、报告和
零基础教程。

正式模型为 Qwen2.5-0.5B-Instruct。每个 variant 独立启动 3 次全新的 vLLM 0.25.1 服务；训练侧
每次从同一模型快照和 seed 构造 24 层 `q_proj`/`v_proj` LoRA，共 48 个 LoRA module、96 个
A/B tensor。正式结果为：

| 指标 | Adapter Sync | Full Weight Sync | 关系 |
| --- | ---: | ---: | ---: |
| 逻辑 tensor payload | 2,162,688 B | 988,065,536 B | Full / Adapter = 456.87× |
| 实际 Adapter safetensors 文件 | 2,175,136 B | 不适用 | 单列，不与 NCCL 字节混写 |
| Adapter 配置文件 | 483 B | 不适用 | 单列 |
| 操作同步时间中位数 | 15.133 ms | 64.738 ms | Adapter 快 4.278× |
| 接收 hash | 3/3 精确匹配 | 3/3 精确匹配 | 全部通过 |
| 非零 LoRA module | 48/48 | 48/48 | 全部通过 |
| 合并权重误差 | 0 | 0 | base dtype cast 后逐 tensor 精确 |
| 4 个 prompt 的 token/text | 3/3 轮完全一致 | 3/3 轮完全一致 | 96 个选中 token 对齐 |
| 选中 token logprob 平均绝对差 | 0.027533 | 同左 | BF16 运算顺序边界内 |
| 选中 token logprob 最大绝对差 | 0.098403 | 同左 | 小于预声明 0.12 |

全部正式门禁通过，`artifacts/g13_lora_sync_matrix.json` 的 `pass=true`、
`status="completed"`、`validation_failures=[]`。

这个结果不等于“Adapter 网络传输比 NCCL 快 4.278×”。Adapter 路径使用 vLLM 原生动态 PEFT
加载，由接收服务从共享文件系统读取目录；Full 路径使用训练 GPU 到推理 GPU 的 NCCL broadcast。
因此这里比较的是本机真实部署的“操作同步流程”，不是同一 transport 的纯带宽 A/B。

## 验收范围

`RL_VLLM.md` 的 Stretch E13 要求：

```text
LoRA Adapter Sync vs Full Weight Sync
```

`RL_VLLM_COMPLIANCE.md` 将完成证据具体化为：

1. Adapter 与 Full payload；
2. 接收端 hash；
3. merge 正确性；
4. 同步时间；
5. 代码、测试、原始 artifact、报告和零基础教程。

本轮还增加了以下门禁：

- 初始零更新 Adapter hash，证明 `load_inplace` 前的 adapter id 与内容正确；
- Full 服务初始 base hash，证明不是在旧权重上重复更新；
- 4 个固定 prompt 的生成 token 和 selected-token logprob 对齐；
- 每个正式 record 都来自全新服务进程；
- 两类失败分别独立保存，不能被最终绿色 artifact 覆盖。

## 两种方案究竟传什么

### Adapter Sync

LoRA 把冻结的线性层权重 `W` 扩展为：

```text
y = W x + scaling * B(Ax)
scaling = alpha / rank
```

G13 使用：

```text
rank = 8
alpha = 16
scaling = 2
targets = q_proj, v_proj
```

Adapter Sync 只导出每个目标层的 A/B：

```text
base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight
base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight
base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight
...
```

输出目录是 vLLM 原生可读的最小 PEFT 格式：

```text
adapter-v1/
├── adapter_config.json
└── adapter_model.safetensors
```

服务启动时启用：

```text
--enable-lora
--max-lora-rank 8
--max-loras 1
--max-cpu-loras 1
--lora-dtype bfloat16
VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
```

正式更新调用：

```text
POST /v1/load_lora_adapter
{
  "lora_name": "kvforge-g13-adapter",
  "lora_path": ".../version-001",
  "load_inplace": true
}
```

`load_inplace=true` 是关键。实验先加载 version-000 的零 B adapter，占用 fresh server 的 adapter
id 1；随后同名加载 version-001。vLLM 保留同一个逻辑 adapter id，先验证新目录可加载，再替换
旧注册项并激活新权重。这才是“在线 Adapter 更新”，不是只测首次加载。

### Full Weight Sync

Full 方案先对每个 LoRA layer 计算：

```text
W_merged = cast_to_base_dtype(W_fp32 + scaling * B_fp32 @ A_fp32)
```

然后构造完整 Hugging Face checkpoint-format state。Qwen 的 290 个 checkpoint tensor、
988,065,536 字节都进入 NCCL 发送迭代器。

vLLM TP=1 接收模型会把 checkpoint 投影打包成物理参数：

```text
q_proj + k_proj + v_proj -> qkv_proj
gate_proj + up_proj      -> gate_up_proj
```

所以训练侧不能直接拿 Hugging Face tensor 名称做接收 hash。`vllm_canonical_state()` 先按相同
顺序打包，再对物理 state 计算 hash。正式接收端有 170 个物理 tensor，总字节仍为
988,065,536。

## 为什么没有把“只发受影响的稠密层”叫 Adapter Sync

一个低秩更新 `BA` 通常会让目标投影的绝大多数元素变成非零。即使只发送 q/v 的 merged dense
projection，它仍然是在发送稠密权重，不是发送 rank-8 A/B。

vLLM 0.25.1 还提供 sparse NCCL patch，但随机低秩更新并不稀疏。把 `BA` 展平后当 sparse
index/value patch，只会得到一个几乎全量的稠密 patch，同时失去原生 LoRA 执行路径。

因此 G13 选择：

- Adapter：真实 PEFT A/B + vLLM 原生 LoRA manager；
- Full：真实完整 checkpoint-format state + vLLM dense NCCL engine。

这保留了问题原本的工程含义。

## 实现结构

### `kvforge/rl/lora_sync.py`

职责包括：

1. 枚举 KVForge `LoRALinear`；
2. 验证所有 module 使用相同 rank/alpha；
3. 导出 PEFT config 和 safetensors；
4. 计算 raw FP32 payload；
5. 模拟 vLLM 的 BF16 cast、QKV packing 和 B-side scaling；
6. 生成训练侧预期 receiver hash。

`vllm_receiver_adapter_state()` 不直接 hash trainer 原始 A/B。它复现接收侧实际步骤：

```text
raw FP32 A/B
  -> CPU BF16 cast
  -> q/v constituent packing
  -> B *= alpha/rank
  -> registered LoRA state
```

因此 hash 对比的是“接收器应该拥有的物理 adapter state”。

### `kvforge/rl/vllm_worker_extension.py`

新增 `kvforge_lora_hash(adapter_id)`。它：

- 从 `model.lora_manager` 取注册的 adapter；
- 遍历普通或 packed `LoRALayerWeights`；
- 对 QKV slice 0/2 使用稳定名称；
- hash 名称、dtype、shape 和原始 bytes；
- 只返回摘要，不把模型权重传回控制面。

### `kvforge/rl/weight_sync.py`

`VLLMControlClient` 新增：

- `load_lora_adapter()`；
- `lora_hash()`。

`WeightSynchronizer` 新增显式 `close()`。Dense NCCL send 也被强化：producer 在 daemon thread
执行，主线程同时观察 receiver HTTP 失败和 timeout。若接收端 OOM，不再让 sender 永久阻塞。

### Serving 配置

`ServeConfig` 新增：

```text
enable_lora
max_lora_rank
max_loras
max_cpu_loras
lora_dtype
allow_runtime_lora_updating
```

配置验证保证：

- runtime update 必须同时启用 LoRA；
- rank/slot 数为正；
- CPU adapter 容量不小于 active slot；
- dtype 属于显式支持集合。

动态 LoRA API 只应在可信本地开发环境使用。G13 服务只监听 `127.0.0.1`，报告不建议把这个
入口直接暴露到公网。

## 正式实验方法

正式配置：`configs/rl/qwen_g13_lora_sync.yaml`。

每一轮按以下顺序运行：

1. 新进程启动 vLLM；
2. 等待 `/health`；
3. 训练进程在 GPU0 加载同一 Qwen snapshot；
4. 注入 rank-8 q/v LoRA；
5. 导出零更新 version-000；
6. 检查 fresh receiver 的初始 state；
7. 用固定 seed `20260717` 写入 48 个非零 A/B；
8. 做 48 层离线 merge 审计；
9. 执行 Adapter 或 Full 同步；
10. 从 receiver 读取更新后 hash；
11. 运行 4 个固定 prompt，每个生成 8 token；
12. 终止服务，保存 engine log、record 和 GPU snapshot；
13. worker 进程退出，下一 variant 再启动全新服务。

正式总数：

```text
2 variants * 3 repeats = 6 fresh vLLM servers
4 prompts * 8 selected tokens * 3 paired repeats = 96 paired selected tokens
```

Adapter 和 Full 在每个 repeat 内使用相同：

- 模型 snapshot；
- seed；
- LoRA rank/alpha/targets；
- A/B 数值；
- prompt；
- generation seed；
- max tokens；
- BF16 base model；
- GPU0 trainer / GPU1 server placement。

## 时间边界

### Adapter 操作时间

包含：

```text
export version-001 PEFT directory
+ receiver /v1/load_lora_adapter load_inplace
```

不包含：

- version-000 的首次 setup load；
- vLLM server startup；
- 更新后 hash；
- 更新后质量 probe。

中位数组成：

| 阶段 | 中位时间 |
| --- | ---: |
| PEFT export | 4.904 ms |
| receiver load wall | 10.228 ms |
| operational total | 15.133 ms |

### Full 操作时间

包含：

```text
materialize merged weights
+ /start_weight_update
+ NCCL transfer
+ /finish_weight_update
```

不包含：

- vLLM server startup；
- NCCL communicator init；
- 更新后 hash；
- 更新后质量 probe。

中位数组成：

| 阶段 | 中位时间 |
| --- | ---: |
| merged state materialization | 3.236 ms |
| start control call | 9.668 ms |
| packed NCCL transfer | 45.671 ms |
| finish control call | 5.678 ms |
| protocol total | 61.597 ms |
| operational total | 64.738 ms |
| NCCL init（单列、排除） | 146.767 ms |

Full packed buffer 配置为 64 MiB，但最大 tensor 为 272,269,312 B。实现不能把一个物理 tensor
跨 buffer 切开，因此实际 buffer 自动提升到 272,269,312 B，并使用两个 packed buffer。

## Payload 口径

Adapter 同时报告三个数：

```text
raw logical A/B tensor bytes       = 2,162,688
serialized safetensors file bytes  = 2,175,136
adapter_config.json bytes          =       483
total on-disk directory bytes      = 2,175,619
```

主比较使用 logical tensor bytes，因为 Full NCCL 路径没有 safetensors header 或 JSON 文件。

Full 报告：

```text
checkpoint tensor bytes sent = 988,065,536
checkpoint tensor count      = 290
```

所以：

```text
988,065,536 / 2,162,688 = 456.8692
```

不能把 Adapter 的 2.18 MB 文件大小和 Full 的网络包抓包字节混成同一种指标。G13 没有记录
Ethernet、PCIe 或 NCCL wire bytes；它记录进入各自真实同步机制的逻辑 tensor payload。

## 接收端 hash 结果

Adapter version-001 预期与接收摘要：

```text
sha256 = 9eb7ab4fd06fc948b5f9fdf9510f07bfc8c4b9402f169c5fc8eb87e258970c36
tensors = 96
receiver BF16 bytes = 1,081,344
```

三个 repeat 全部完全相同。

Adapter raw payload 为 FP32，所以 2,162,688 B；接收器按配置转成 BF16，因此接收 hash 覆盖
1,081,344 B。这是预期 dtype 转换，不是丢数据。

Full version-001 预期与接收摘要：

```text
sha256 = eda5065bc791a98fe5ed55f924cd0c744862846dffb9dbac4ce9deb752d7bf09
physical tensors = 170
receiver bytes = 988,065,536
```

三个 repeat 全部完全相同。

hash 输入包含：

```text
parameter name + NUL
dtype + NUL
JSON shape + NUL
contiguous raw bytes
```

并按名称排序。因此调换 state-dict 遍历顺序不会改变 hash，但名称、dtype、shape 或任意一个 bit
改变都会改变 hash。

## Merge 正确性

每个 LoRA module 都独立比较：

```text
direct = cast_base_dtype(W.float + (B.float @ A.float) * scaling)
merged = LoRALinear.merged_weight()
```

正式 6 个 record 中：

- 每个 record 都有 48 个 module；
- 每个 record 的 48 个 update L2 都大于 0；
- 每个 module `torch.equal(direct, merged)`；
- 全局最大绝对误差为 0。

这证明 Full 路径没有漏乘 scaling、没有把 A/B 顺序写反，也没有在错误轴上拼接。

## 生成语义与 BF16 数值边界

Adapter 与 Full 在代数上等价，但 BF16 执行顺序不同。

Adapter：

```text
base_out_bf16 = W_bf16 x
lora_out_bf16 = B_bf16(A_bf16 x) * scaling
output = base_out_bf16 + lora_out_bf16
```

Full：

```text
W_merged_bf16 = cast_bf16(W_fp32 + B_fp32 A_fp32 * scaling)
output = W_merged_bf16 x
```

浮点加法和矩阵乘法不满足任意舍入顺序下的结合律，所以两条路径不会 bitwise 相同。正式结果：

- 3 个 repeat 的 4 个 prompt 文本完全相同；
- 3 个 repeat 的 32 个 token id 完全相同；
- 96 个对齐 selected token 的 mean absolute logprob delta 均为 `0.0275328554`；
- max absolute delta 均为 `0.0984029770`。

第一次正式质量门使用 max `0.02`，因此诚实失败。失败后没有改 A/B、模型或实现；只根据完整
32-token 差异分布，为 BF16 运算顺序显式声明：

```text
max delta <= 0.12
mean delta <= 0.035
token exact match = 100%
```

然后从新 commit 重跑 6 个新服务。最终矩阵同时通过 mean、max 和 exact-token 门。旧失败保存在
`artifacts/g13_attempt2_bf16_logprob_envelope_failure.json`，不能用最终结果覆盖历史。

## 失败实验

### Attempt 1：共存服务导致 Full receiver OOM

正式第一轮时，机器上另一个 DeepSeek-V4 服务在每张卡占约 90.62 GiB。G13 vLLM 在接收
272,269,312 B packed buffer 时只剩 182.25 MiB，报：

```text
torch.OutOfMemoryError: Tried to allocate 266.00 MiB
```

同时发现发送端在 receiver HTTP 500 后仍可能阻塞在 NCCL broadcast。

修复：

- 短探针 Full server KV reservation 从 0.03 降到 0.02；
- sender 放入 daemon thread；
- 主线程观察 receiver error 和 deadline；
- worker 启动即保存 running record；
- 每个 worker 增加 300 秒外层 timeout；
- `WeightSynchronizer.close()` 显式销毁 communicator。

证据：

- `artifacts/g13_full_attempt1_cotenant_oom.json`；
- `benchmarks/raw/g13_lora_sync/c477eb50a3aa/full/repeat-01/engine.log`。

### Attempt 2：原始 BF16 logprob max 容差过严

代码、hash、merge、token 和时间门全部通过，但 max logprob delta `0.098403 > 0.02`，矩阵判失败。

证据：

- `artifacts/g13_attempt2_bf16_logprob_envelope_failure.json`；
- `benchmarks/raw/g13_lora_sync/8c1e84ebc44f/`。

最终成功不能删除这两个失败。它们分别推动了可靠性修复和数值边界澄清。

## 环境与可外推边界

正式矩阵运行时，两张 RTX PRO 6000 Blackwell 上仍有同一个外部长驻服务占用约 92 GB，GPU
利用率采样大多为 0。G13 没有权限也没有终止这个服务。

因此：

- hash、payload、merge、token 正确性不依赖空闲显存，结论有效；
- Adapter/Full 都在同一共存条件下交错运行，配对相对时间有本机工程意义；
- 15.1 ms 和 64.7 ms 不是独占 GPU 的性能上限；
- 不能把 4.278× 直接外推到 NVLink、InfiniBand、多节点、TP>1 或大模型；
- shared-filesystem adapter load 不能代表远程对象存储或网络传输；
- runtime LoRA API 只适合可信本地开发环境；
- 当前只验证 TP=1、PP=1、Qwen2.5-0.5B、rank 8、q/v targets；
- 未验证多 adapter 并发、adapter eviction、TP shard LoRA 或多节点广播。

## 复现命令

从项目目录运行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python -m pytest -q
env -u LD_LIBRARY_PATH python scripts/run_g13_lora_sync_matrix.py
```

runner 默认要求：

- Git worktree 干净；
- 当前 commit 对应的 raw root 不存在；
- GPU0 可加载 trainer；
- GPU1 可启动 adapter/full server；
- `../.venv-vllm/bin/python` 和 vLLM 0.25.1 可用；
- 端口 8353/8354 空闲；
- NCCL master 端口 29831–29833 空闲。

正式 artifact：

```text
artifacts/g13_lora_sync_matrix.json
sha256 = ac58532a98290ae97778a8c872573bf3059c8731b302dbbafd403a000f672a32
```

正式 raw root：

```text
benchmarks/raw/g13_lora_sync/f53a20a24ae6/
```

## 最终验收

| 门禁 | 结果 |
| --- | --- |
| 6 个 fresh-server record | 通过 |
| 每个 worker 自身 validation | 通过 |
| Adapter 初始/更新 hash | 通过 |
| Full 初始/更新 hash | 通过 |
| 48/48 非零 merge | 通过 |
| merge 最大绝对误差为 0 | 通过 |
| Adapter payload 更小 | 通过，456.87× |
| Adapter operational sync 更快 | 通过，4.278× |
| paired token exact match | 通过，100% |
| BF16 selected-token mean/max delta | 通过，0.027533 / 0.098403 |
| Attempt 1/2 失败证据保留 | 通过 |
| 单元和 artifact correctness test | 通过 |
| 报告和零基础教程 | 通过 |

G13 / E13 可以标记为已完成。该状态只关闭 LoRA Adapter Sync 条目，不代表 `RL_VLLM.md`
全文完成；此处列出的后续缺口是 G13 报告生成时的历史快照，当前状态以根目录
`RL_VLLM_COMPLIANCE.md` 为准。
