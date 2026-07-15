# 第 2 章：模型注册与 KV Cache 数学

## 2.1 本章目标

完成本章后，你应能：

- 找到一个本地 Hugging Face checkpoint 的真实 snapshot；
- 从 `config.json` 读出层数、hidden size、Q head、KV head 和 context length；
- 区分 MHA、GQA、MQA 与 MLA；
- 手算 BF16/FP8 的理论 KV bytes/token；
- 理解“理论 token capacity”为什么不等于 vLLM 实际 capacity；
- 用 `kvforge model inspect` 生成可追溯的模型清单；
- 运行真实 vLLM TP=2 smoke test并判断回退是否生效。

## 2.2 checkpoint 目录里有什么

一个常见 Hugging Face 模型目录至少包含：

```text
config.json
tokenizer.json 或 tokenizer.model
tokenizer_config.json
model.safetensors 或多个 model-xxxxx-of-xxxxx.safetensors
generation_config.json（可选）
```

`config.json` 描述网络结构；`model.safetensors` 保存参数；tokenizer 文件负责把文本映射
成 token id。只看到一个模型名并不能进行容量估算，必须以实际 `config.json` 为准。

本机 Qwen2.5-0.5B-Instruct 的 Hugging Face cache 目录是：

```text
/home/wenlong/llmads/infra-formyself/.cache/huggingface/hub/
└── models--Qwen--Qwen2.5-0.5B-Instruct/
    └── snapshots/
        └── 7ae557604adf67be50417f59c2c2f167def9a775/
```

长 hash 是 snapshot revision。不要把 `blobs/` 里的匿名大文件直接当作模型目录；
snapshot 中的 symlink 才把 config、tokenizer 和权重组织成一个可加载 checkpoint。

## 2.3 Transformer 结构字段

KVForge 从 Qwen 的 `config.json` 得到：

| 字段 | 实际值 | 含义 |
| --- | ---: | --- |
| `num_hidden_layers` | 24 | Transformer block 数 |
| `hidden_size` | 896 | 每个 token 的主隐藏向量宽度 |
| `num_attention_heads` | 14 | Query head 数 |
| `num_key_value_heads` | 2 | Key/Value head 数 |
| `head_dim` | 64 | 每个 attention head 的维度，`896 / 14` |
| `vocab_size` | 151,936 | token vocabulary 大小 |
| `max_position_embeddings` | 32,768 | 配置声明的最大上下文 |

### MHA

Multi-Head Attention 中 Q、K、V head 数相同。例如 Q=16、KV=16。每个 Query head 都有
自己对应的 K/V head，KV Cache 最大。

### GQA

Grouped-Query Attention 让多个 Query head 共享一个 KV head。例如当前模型 Q=14、KV=2，
每 7 个 Query head 共享一组 K/V。这样能显著减少 KV Cache，但仍保留多个 KV 组。

### MQA

Multi-Query Attention 是 KV head=1 的极端共享形式。所有 Query head 共享同一组 K/V，
KV Cache 更小。

### MLA

Multi-head Latent Attention 使用潜在表示压缩 K/V，不能只套用普通
`num_kv_heads × head_dim` 公式。模型 config 若声明 MLA，需要走模型特定估算器。

## 2.4 KV bytes/token 的公式

对普通 MHA/GQA/MQA，每层、每个 token 需要保存 Key 和 Value：

```text
KV bytes per token
= 2 × num_layers × num_kv_heads × head_dim × bytes_per_element
```

最前面的 `2` 是 K 和 V 两份，不是双 GPU。

常见数据类型大小：

| dtype | bytes/element |
| --- | ---: |
| FP32 | 4 |
| FP16 | 2 |
| BF16 | 2 |
| FP8 | 1 |

当前 Qwen 的 BF16 计算：

```text
2 × 24 × 2 × 64 × 2
= 12,288 bytes/token
```

也就是每个缓存 token 约 12 KiB。FP8 理论上会变成 6,144 bytes/token，但 FP8 还要考虑
scale、block metadata、kernel 支持与质量评测，不能只把容量翻倍就声称方案完成。

## 2.5 从可用显存估算 token capacity

如果有 60 GiB 真正可用于 KV：

```text
60 × 1024³ / 12,288
= 5,242,880 tokens
```

运行：

```bash
kvforge model inspect \
  --model-path ../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --kv-dtype bf16 \
  --available-kv-memory-gib 60 \
  --output artifacts/model_manifest.json
```

结果还包括：

- 290 个存储 tensor；
- 494,032,768 个实际存储参数元素；
- 全部权重声明为 BF16；
- safetensors 文件大小 988,097,824 bytes；
- attention 类型为 GQA。

参数计数来自 safetensors header 中每个 tensor 的 shape，不是用文件大小除以 2 猜测。
文件还包含 header、对齐和 metadata，因此文件字节数不等于纯参数字节数。

## 2.6 理论容量与 vLLM 实际容量为何不同

理论公式只计算模型 K/V tensor。vLLM 还必须为以下内容留空间：

- 模型权重；
- CUDA context、NCCL communicator 与 kernel workspace；
- activation 和采样中间量；
- KV block metadata 与 allocator 粒度；
- 运行时安全余量；
- 可能的 CUDA Graph buffer。

M0 的 TP=2 smoke test 设置 `gpu_memory_utilization=0.25`。vLLM 实际报告每卡可用 KV
显存约 22.34 GiB，两卡总 KV capacity 为 3,904,000 tokens。用公式反推：

```text
22.34 GiB × 2 / 12,288 bytes/token
≈ 3.9 million tokens
```

这与 vLLM profiling 结果一致。这里 `×2` 表示 TP=2 两卡共同持有分片 KV；它与公式中
K/V 两份的 `2` 不是同一件事。

## 2.7 真实双卡 vLLM smoke test

当前机器的稳定命令：

```bash
env -u LD_LIBRARY_PATH \
  NCCL_P2P_DISABLE=1 \
  CUDA_VISIBLE_DEVICES=0,1 \
  ../.venv-vllm/bin/python scripts/vllm_model_smoke.py \
  --model-path ../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --output artifacts/vllm_model_smoke_tp2.json \
  --tensor-parallel-size 2 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.25 \
  --max-tokens 16
```

脚本在 TP>1 时默认传入 `disable_custom_all_reduce=True`。这是当前 PHB 主机的已验证
回退，不是所有机器的通用最佳值。

M0 实测：

| 项目 | 结果 |
| --- | ---: |
| vLLM | 0.25.1 |
| torch | 2.11.0+cu129 |
| TP | 2 |
| load time | 7.055 s |
| generation time | 0.204 s |
| 状态 | ok |

生成文本是否文采出众不是 M0 验收目标。M0 只验证 checkpoint 能被当前 vLLM 真正加载、
两个 TP rank 能通信并完成一次确定性生成。

## 2.8 如何检查版本化 artifact

```bash
python - <<'PY'
import json
from pathlib import Path

model = json.loads(Path("artifacts/model_manifest.json").read_text())
smoke = json.loads(Path("artifacts/vllm_model_smoke_tp2.json").read_text())

print("parameters:", model["stored_tensors"]["parameter_count"])
print("KV bytes/token:", model["kv_estimate"]["bytes_per_token"])
print("vLLM:", smoke["vllm"])
print("TP:", smoke["tensor_parallel_size"])
print("status:", smoke["status"])
PY
```

成功标准是参数与 KV 公式正确、TP=2、`status=ok`。若 artifact 来自另一模型或另一次
环境，不要只看文件名，应读取 `model_path`、版本和时间戳。

## 2.9 常见错误

### 错误一：对 venv Python 调用 `resolve()`

虚拟环境的 `bin/python` 往往是指向基础 Python 的 symlink。把它解析成真实路径再执行，
会绕过虚拟环境，出现 `ModuleNotFoundError: No module named 'vllm'`。KVForge 的探针保留
venv entrypoint symlink，只把相对路径转成绝对路径。

### 错误二：把 96 GB 全部当作 KV

权重、workspace 和 runtime 都占显存。必须先给出理论上限，再以 vLLM profiling 修正。

### 错误三：忘记 TP 如何分 KV

若 KV head 能被 TP 整除，每个 rank 保存一部分 KV heads。若不能整除，框架可能复制 KV
head 或拒绝配置；不能简单假设所有模型在 TP=2 时 KV capacity 都精确翻倍。

### 错误四：模型能加载就声称质量正确

Smoke test 只证明运行路径。FP8、量化或 RL 后模型质量必须由 perplexity、Exact Match、
固定 seed 输出对比等专门实验验收。

## 2.10 本章练习与验收

1. 若模型 32 层、8 个 KV head、head dim=128、BF16，KV bytes/token 是多少？
2. 同一个模型切到 FP8 后理论值是多少？
3. 为什么 GQA 的 KV Cache 比相同 Q head 数的 MHA 小？
4. 为什么 60 GiB 理论容量可能高于 vLLM 实际容量？
5. 用 `model_manifest.json` 找到实际参数数、context length 和 attention type。

验收清单：

- [ ] 能手算当前模型的 12,288 bytes/token；
- [ ] `model_manifest.json` 已生成且参数计数为 494,032,768；
- [ ] 能解释理论 5,242,880 与 vLLM 3,904,000 token 的差异；
- [ ] TP=2 smoke artifact 为 `status=ok`；
- [ ] 知道当前主机为何禁用 custom all-reduce。

