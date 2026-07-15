# 教程 05：从零实现 SFT、LoRA、FSDP2 与断点恢复

本章适合第一次接触训练的人。我们会先解释“训练到底更新什么”，再运行单卡和双卡
FSDP2，最后亲手检查 Loss、checkpoint hash、显存和 profiler。

## 1. SFT 是什么

Supervised Fine-Tuning（SFT，监督微调）给模型一组“输入—标准回答”，让模型提高标准
回答 token 的概率。本项目的数据每行类似：

```json
{
  "prompt": "Problem: 2 + 1\\nResponse:",
  "response": "<reasoning>...</reasoning>\\n<answer>3</answer>"
}
```

模型读入 Prompt 和 Response，但 Loss 只监督 Response。代码把 Prompt 对应 label 设成
`-100`；PyTorch Cross Entropy 遇到 `-100` 会忽略该位置。如果不做 mask，训练会浪费
容量去背诵题目本身。

查看前三条数据：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
sed -n '1,3p' data/sft/math_train.jsonl
```

重新生成数据：

```bash
python scripts/generate_math_sft_data.py \
  --output data/sft/math_train.jsonl --count 96
```

生成器无随机依赖，同样参数会得到同样内容。

## 2. 为什么使用 LoRA

全量微调会更新约 4.94 亿个 base parameters。LoRA 冻结它们，只给选中的 Linear 加一个
低秩更新：

```text
y = W x + scale * B(Ax)
```

`W` 是冻结原权重；`A` 是 `rank × input_dim`；`B` 是 `output_dim × rank`。rank=8 时，
训练量远小于完整 `W`。本项目在每层 `q_proj` 和 `v_proj` 注入，共训练 540,672 个参数。

`B` 初始化为 0，因此刚注入时 `B(Ax)=0`，模型输出与原模型完全一致。单元测试：

```bash
python -m pytest tests/unit/test_lora.py -q
```

本实现没有依赖 PEFT，目的是让你能读完全部 LoRA 逻辑。它不是要替代 PEFT 的全部功能；
生产中还需考虑 adapter merge、多 adapter、quantized base 和 Hub 格式兼容。

## 3. Single、DDP 和 FSDP2 的区别

- Single：所有参数、gradient 和 optimizer state 都在一张 GPU。
- DDP：每张 GPU 保存完整模型，各算不同 batch，再同步 gradient。
- FSDP2：参数在 GPU 间分片；forward 前 All-Gather 需要的参数，backward 后用
  Reduce-Scatter 分发 gradient。

KVForge 使用 PyTorch composable API：

```python
from torch.distributed.fsdp import fully_shard
fully_shard(layer, mesh=mesh)
fully_shard(model, mesh=mesh)
```

这是 FSDP2。只看到 `torchrun` 或两个 GPU 有占用，不足以证明用了 FSDP2；正式 artifact
还记录 API 名、world size 和 24 个 sharded layers，Profiler 也能看到 All-Gather 与
Reduce-Scatter。

## 4. Activation Checkpointing 是什么

普通训练保存 forward activation，backward 时直接使用。Activation Checkpointing 少存
一部分 activation，backward 再计算一次 forward，因此：

- 优点：降低 allocated memory；
- 代价：增加计算，可能降低 throughput。

它与“保存训练 checkpoint 到磁盘”不是一回事：前者是 GPU 内存优化，后者是故障恢复。

## 5. 运行单卡训练

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
python -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_single.yaml \
  --max-steps 2
```

关键参数：

- `batch_size_per_rank: 1`：每个 rank 一次处理一个样本；
- `max_seq_len: 128`：输入最多 128 tokens；
- `bf16: true`：矩阵计算使用 BF16；
- `fused_adamw: true`：使用 fused optimizer kernel；
- `save_every_steps: 2`：step 2 保存 checkpoint。

预期看到 `step=1 loss=...`、`step=2 loss=...`。Checkpoint 在
`outputs/m3/qwen-sft-single/step-000002/`。

## 6. 从 checkpoint 恢复单卡

```bash
python -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_single.yaml \
  --resume-from outputs/m3/qwen-sft-single/step-000002 \
  --max-steps 4
```

加载流程会计算保存时和恢复后的 trainable SHA-256。`hash_match=false` 会直接终止，避免
在错误 adapter 上悄悄续训。

## 7. 运行双卡 FSDP2

当前机器必须沿用 M0 的 NCCL 稳定回退：

```bash
env -u LD_LIBRARY_PATH NCCL_P2P_DISABLE=1 \
python -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_fsdp2.yaml \
  --max-steps 2
```

`torch.distributed.run` 会建立 rank 0 和 rank 1；`LOCAL_RANK` 决定各自 GPU。KVForge 会
检查 world size 必须为 2，不能误用单进程后仍标成 FSDP2。

恢复：

```bash
env -u LD_LIBRARY_PATH NCCL_P2P_DISABLE=1 \
python -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_fsdp2.yaml \
  --resume-from outputs/m3/qwen-sft-fsdp2/step-000002 \
  --max-steps 4
```

恢复 FSDP2 必须让两个 rank 一起调用 DCP load；不能只在 rank 0 加载后假设参数会自动
广播。

## 8. 一条命令运行正式验收

```bash
python scripts/run_m3_training_matrix.py
python scripts/render_m3_report.py
```

脚本会清理 `outputs/m3/qwen-sft-single` 与 `qwen-sft-fsdp2` 的旧生成物，然后依次运行
四个阶段。任何命令退出非 0、Loss 差值大于 `1e-5`、resume hash 不同或最终 hash 不同，
脚本都会失败，不生成“通过”结论。

关键产物：

- `benchmarks/processed/m3_training_summary.json`：总验收；
- `benchmarks/raw/m3/*.log`：四个子进程原始日志；
- `artifacts/m3/*.json`：每次 invocation 的配置、steps、显存、Profiler；
- `outputs/m3/*/step-*`：可恢复 DCP checkpoint（不提交 Git）；
- `outputs/m3/*/profiler/*.json.gz`：Chrome trace（不提交 Git）。

## 9. 读懂两个 throughput

正式 FSDP correctness 配置故意让两个 rank 处理同一 batch：

```text
compute tokens = rank 0 tokens + rank 1 tokens
unique tokens  = 去重后的逻辑训练 tokens
```

因此 FSDP2 的 compute token/s 约是 unique token/s 的两倍。此模式用于比较 Loss，不用于
证明 Data Parallel scaling。真正吞吐实验必须让 rank 处理不同数据，并固定 global batch；
该消融放到 M5。

## 10. 读懂显存

Artifact 同时记录：

- `peak_allocated_bytes`：Tensor 实际申请的最大显存；
- `peak_reserved_bytes`：PyTorch allocator 向 CUDA 保留的最大显存。

FSDP2 本轮 allocated 略低，但 reserved 更高并不矛盾：All-Gather buffer 和 allocator cache
会扩大 reservation。不要只挑一个更好看的数字。

## 11. 用 Profiler 定位通信

安装 Chrome 或 Perfetto 后，可打开 `.json.gz` trace。搜索：

```text
ncclDevKernel_AllGather
ncclDevKernel_ReduceScatter
Optimizer.step#AdamW.step
```

紧凑 artifact 只汇总底层 `ncclDevKernel_*`，不再把 `record_param_comms`、c10d 父事件
重复相加。CUDA streams 会并行，所以 kernel device time 之和不能直接除以 wall time当作
百分比。

## 12. 常见失败

### Resume 报 frozen base missing keys

Adapter-only checkpoint 不包含 frozen base，加载必须 `strict=False`。Base 仍由配置中的
同一个 `model_path` 提供；若换了 base snapshot，hash 只验证 adapter，不会保护 base，
生产系统应再校验 base weight hash。

### FSDP2 第一次 collective 卡住

确认同时使用 `env -u LD_LIBRARY_PATH` 和 `NCCL_P2P_DISABLE=1`。再查看 M0 的默认 P2P
失败证据，不能把 timeout 简单归因于训练代码。

### 两种模式 Loss 不同

依次核对 seed、数据是否 replicated、LoRA 初始化、BF16 policy、optimizer 参数、
gradient accumulation 和 Flash Attention nondeterminism。先比较 step 1，再比较 resume 后。

## 13. 自己验收

```bash
python - <<'PY'
import json
from pathlib import Path
d = json.loads(Path('benchmarks/processed/m3_training_summary.json').read_text())
print(d['loss_consistency'])
print(d['final_parameter_hash_match'])
print(d['resume_pass'])
PY
```

预期三项分别为 `pass: true`、`true`、`true`。然后阅读报告中的证据边界，确认自己不会
把 4-step correctness run 写成“模型已经训练完成”或“FSDP2 已实现线性加速”。
