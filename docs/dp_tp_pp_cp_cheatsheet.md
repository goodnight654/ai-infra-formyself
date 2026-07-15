# DP / TP / PP / EP / SP / CP 并行训练速查与 Toy TP 代码思路

## 1. 五种并行维度

| 并行方式 | 切分对象 | 主要通信 | 解决的问题 |
| --- | --- | --- | --- |
| DP/DDP | batch | gradient all-reduce | 提高吞吐 |
| FSDP | 参数、梯度、optimizer state | all-gather + reduce-scatter | 降低常驻状态显存 |
| TP | Linear/attention 权重与 hidden/head | all-reduce / all-gather | 单层太大、单卡放不下 |
| PP | transformer layers | stage 间 send/recv activation | 模型深度过大 |
| EP | MoE experts / routed tokens | all-to-all dispatch + combine | 稀疏专家模型容量与局部性 |
| SP/CP | sequence/context tokens | all-gather、reduce-scatter、ring | 长上下文 activation/attention |

3D parallel 通常指 DP × TP × PP。例如 64 GPU 可以组织为 DP=8、TP=4、PP=2。

## 2. Column-parallel linear

普通 Linear：

```text
Y = X W^T, W shape = [out, in]
```

按输出维切 `W` 的行：

```text
rank 0: W0 [out/2, in] → Y0 [*, out/2]
rank 1: W1 [out/2, in] → Y1 [*, out/2]
```

forward 不需要通信，输出保持分片。backward 计算输入梯度时，每个 rank 只有局部贡献，所以需要 all-reduce `dX`。

本项目用 `_CopyToTensorParallel` 实现：forward identity、backward all-reduce。

## 3. Row-parallel linear

按输入维切 `W` 的列，输入也已分片：

```text
rank 0: Y0_partial = X0 W0^T
rank 1: Y1_partial = X1 W1^T
Y = all_reduce(Y0_partial + Y1_partial)
```

本项目用 `_ReduceFromTensorParallel` 实现：forward all-reduce、backward identity。

## 4. Transformer block 如何切

```mermaid
flowchart LR
    X["Replicated hidden X"] --> LN1["LayerNorm"]
    LN1 --> Q0["rank0 Q/K/V heads 0..H/2"]
    LN1 --> Q1["rank1 Q/K/V heads H/2..H"]
    Q0 --> A0["local attention"]
    Q1 --> A1["local attention"]
    A0 --> R1["row-parallel output projection"]
    A1 --> R1
    R1 --> AR1["all-reduce → replicated attention output"]
    AR1 --> RES1["residual + LayerNorm"]
    RES1 --> C0["rank0 MLP columns"]
    RES1 --> C1["rank1 MLP columns"]
    C0 --> R2["row-parallel down projection"]
    C1 --> R2
    R2 --> AR2["all-reduce → replicated block output"]
```

Q、K、V 按 attention heads 切分，每个 rank 独立计算自己的 heads；attention output projection 再通过 row-parallel all-reduce 合并。MLP 的 expansion 层按列切，contraction 层按行切。

## 5. 为什么需要自定义 autograd collective

直接在 forward 调用原地 `dist.all_reduce(tensor)`，并不能表达标准 TP 的反向语义。两种共轭操作是：

```text
copy_to_tp:    forward identity       / backward all-reduce
reduce_from_tp: forward all-reduce    / backward identity
```

`training/toy_tensor_parallel.py` 用 `torch.autograd.Function` 明确实现这两个规则，因此训练梯度不是只验证 forward 的演示代码。

## 6. TP 与 DP 的 batch 区别

- DP：各 rank 读取不同 batch，global batch = local batch × DP size。
- TP：各 rank 协作计算同一个 batch，不能把 batch 乘 TP size。

本项目所有 TP rank 使用相同输入和 seed。指标中的 tokens/s 是 `batch × sequence / 最慢 rank step time`，没有错误地乘 2。

## 7. 数值正确性验证

每个 TP module 先用相同随机序列创建完整逻辑权重，再只保留当前 rank 的 slice。因此 TP=1 与 TP=2 表示同一组逻辑权重。

正式验证结果：

```text
initial loss absolute error: 0
logits checksum absolute error: 0
rank checksum spread: 0
final loss TP1 == TP2
```

如果只让每个 rank 独立初始化局部 shard，即使 shape 正确，也无法证明 TP 实现等价于原模型。

## 8. 运行

单 rank TP baseline：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=1 \
  training/toy_tensor_parallel.py \
  --model-size tiny --precision fp32 --seq-len 128 --batch-size 32
```

TP=2：

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/toy_tensor_parallel.py \
  --model-size tiny --precision fp32 --seq-len 128 --batch-size 32
```

自动正确性检查与 CSV：

```bash
python scripts/run_tp_benchmarks.py \
  --precision fp32 --seq-len 128 --batch-size 32 \
  --max-steps 210 --warmup-steps 10 --seed 42
```

## 9. 本轮 TP=1 / TP=2

| 指标 | TP=1 | TP=2 |
| --- | ---: | ---: |
| logical parameters | 141,056 | 141,056 |
| local parameters/rank | 141,056 | 91,456 |
| peak allocated/rank | 93.17 MiB | 80.57 MiB |
| step | 1.874 ms | 3.121 ms |
| tokens/s | 2,186,181 | 1,312,338 |

TP=2 本地参数下降约 35.2%，没有减半，是因为 embedding、LayerNorm、lm_head bias/weight tying等仍复制。峰值显存下降约 13.5%，但吞吐只有 TP=1 的约 60.0%。tiny 模型通信/launch 开销占比过高，TP 的价值在这里是理解切分和降低单 rank 模型状态，而不是加速。

## 10. Pipeline parallel 与 bubble

PP 把连续层分到不同 stage。最简单的一次 forward/backward 会让其他 stage 等待，形成 bubble。使用 micro-batches 可以让 pipeline 重叠：

```text
bubble fraction ≈ (pipeline_stages - 1) / micro_batches
```

micro-batch 越多，bubble 越小，但调度与通信次数增加。

## 11. Sequence / Context parallel

- Sequence Parallel 常把 LayerNorm/Dropout 等 activation 沿 sequence 维分片，常与 TP 配合。
- Context Parallel 面向长上下文 attention，把上下文 token 分到多个 rank，并交换 K/V 或局部 attention 结果。

它们与“把 batch 分到不同 rank”的 DP 不同，rank 之间共同处理同一个 sequence/context。

## 12. 选型

- 模型单卡能放下、追求吞吐：优先 DP/DDP。
- optimizer/parameter state 放不下：FSDP/ZeRO。
- 单层矩阵本身放不下：TP。
- 层数很多、希望按 stage 放置：PP。
- context 极长：SP/CP。
- 超大训练：组合 DP/FSDP + TP + PP/CP，但通信拓扑必须与 NVLink/IB 层级匹配。

## 13. EP 与 attention head 的边界

EP 只切 MoE expert，不切 attention heads。开启 EP 后，router 把 token 通过 all-to-all 发到 expert 所在 rank；attention 是否切 heads 仍由 TP 决定。GQA/MQA 还要检查 query/KV heads 与 TP 的整除或 KV 复制条件，详见 `docs/advanced_parallel_quantization_serving.md`。
