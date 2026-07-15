# Mini GPT 单卡训练教程与代码设计思路

本教程对应 `plan.md` 的阶段 1。目标不是训练一个有实际语言能力的模型，而是用一个足够真实、又能快速重复的 GPT 训练任务，理解训练框架的每一层基础设施。

## 1. 为什么使用合成数据

`training/mini_gpt_train.py` 生成如下序列：

```text
x = [17, 18, 19, 20, ...]
y = [18, 19, 20, 21, ...]
```

模型学习 `token[t+1] = token[t] + 1`。这样做有三个好处：

1. 不需要网络或外部数据集，任何机器都能复现。
2. loss 应当明显下降，因此可以检查训练是否真的生效。
3. benchmark 测到的是模型训练路径，而不是磁盘或 tokenizer。

它不能用于评价语言模型质量；后续项目接入真实数据集时，应保留同一套训练、日志和 checkpoint 基础设施。

## 2. 模型结构

代码采用 pre-LayerNorm GPT：

```text
token embedding + position embedding
→ [LayerNorm → causal self-attention → residual]
→ [LayerNorm → MLP → residual]
→ final LayerNorm
→ tied language-model head
→ cross entropy
```

关键设计：

- Q、K、V 用一个线性层一次生成，再切分多头。
- 注意力使用 `scaled_dot_product_attention(..., is_causal=True)`，让 PyTorch 选择合适的 fused kernel。
- 输入 embedding 与输出 head 权重绑定，减少参数并符合常见 GPT 设计。
- `tiny` 用于 CPU 单测，`small` 用于本阶段 benchmark，`medium` 用于更大负载实验。

## 3. 训练主循环为什么这样写

一次 optimizer step 的数据流是：

```python
optimizer.zero_grad(set_to_none=True)
for micro_step in range(gradient_accumulation_steps):
    with autocast(...):
        logits, loss = model(inputs, targets)
        loss = loss / gradient_accumulation_steps
    scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

逐步解释：

1. `zero_grad(set_to_none=True)`：清除上一轮梯度；设为 `None` 通常比填零节省写显存带宽。
2. `autocast`：只让适合的算子使用 fp16/bf16，模型参数仍保留 fp32 master weights。
3. loss 除以累积次数：保证累积 4 个 micro batch 后，梯度尺度仍等价于一个大 batch 的平均 loss。
4. `backward()`：autograd 沿计算图反向计算参数梯度。
5. fp16 使用 `GradScaler`，避免很小的梯度下溢；bf16 指数范围较大，通常不需要 scaling。
6. `optimizer.step()`：AdamW 根据梯度及一、二阶动量更新参数。

## 4. 基本运行命令

CPU 冒烟：

```bash
python training/mini_gpt_train.py \
  --device cpu --model-size tiny --seq-len 16 \
  --batch-size 2 --max-steps 3 --warmup-steps 1
```

单卡 bf16：

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --seq-len 128 --batch-size 8 \
  --max-steps 110 --warmup-steps 10
```

梯度累积（effective batch = 4 × 4 = 16）：

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --batch-size 4 --gradient-accumulation-steps 4 \
  --max-steps 20 --warmup-steps 5
```

## 5. Checkpoint 与恢复

保存：

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --max-steps 20 --warmup-steps 5 \
  --checkpoint benchmarks/checkpoints/mini_gpt.pt
```

恢复到第 30 step：

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --max-steps 30 --warmup-steps 5 \
  --checkpoint benchmarks/checkpoints/mini_gpt.pt \
  --resume benchmarks/checkpoints/mini_gpt.pt
```

checkpoint 保存以下内容：

- 模型参数；
- optimizer state；
- GradScaler state；
- 已完成 step；
- 模型和训练配置；
- Python、CPU Torch、所有 CUDA device 的 RNG state。

只保存模型权重不能严格恢复训练，因为 Adam 动量、loss scale 和随机数序列都会丢失。

## 6. Profiler

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --batch-size 8 --max-steps 8 --warmup-steps 2 \
  --profile --profile-dir benchmarks/profiler/single_gpu
```

产物：

- `key_averages.txt`：按 CUDA self time 排序的 operator 汇总；
- `trace.json`：可在 Chrome trace viewer 中查看的时间线，因为文件较大而被 `.gitignore` 排除。

不要把 profiler 包住数百个 step。这里使用 `wait=1, warmup=1, active=3`，既避开初始化，又控制 trace 大小。

## 7. 复现实验矩阵

```bash
python scripts/run_single_gpu_benchmarks.py \
  --device cuda:0 --model-size small --seq-len 128 \
  --max-steps 110 --warmup-steps 10 --seed 42
```

脚本让每个配置运行在独立 Python 进程中，避免前一个实验的 CUDA allocator cache 污染下一个实验。它生成：

- `benchmarks/single_gpu_amp_vs_fp32.csv`
- `benchmarks/single_gpu_batch_sweep.csv`

计时前后都执行 CUDA synchronize，前 10 step 只预热、不进入均值。

## 8. 本轮真实结论

- 小模型 fp32 最快，不代表 AMP 无用；当前矩阵规模太小，cast/scaler 开销盖过了 Tensor Core 收益。
- fp16/bf16 把峰值 allocated 显存从约 131.2 MiB 降到约 109.2 MiB。
- batch 4 → 32 时，bf16 吞吐约提升 7.5 倍，而峰值 allocated 显存约提升 2.9 倍。
- `first_loss ≈ 6.30`、训练后 `final_loss < 0.4`，证明 forward/backward/optimizer 数据流真实工作。

## 9. 常见问题与面试回答

**autograd 是什么？** 运行 forward 时动态构建计算图，backward 时按链式法则计算叶子参数的梯度。

**fp16 与 bf16 的区别？** fp16 尾数更多、指数范围小；bf16 尾数较少、指数范围与 fp32 接近，因此 bf16 通常更稳定。

**AMP 为什么可能加速？** 降低内存流量，并让矩阵运算使用 Tensor Core；但小模型可能被 launch/cast 等固定开销主导。

**gradient accumulation 的作用？** 在显存只能容纳小 micro batch 时，通过多次 backward 累积梯度模拟更大的 effective batch。

**checkpoint 必须保存什么？** 至少保存 model、optimizer、step、precision scaler、配置和 RNG state。

**为什么 activation 占显存？** backward 需要 forward 的部分中间 Tensor；batch、sequence length、hidden size 和 layer 数增大都会增加保存量。
