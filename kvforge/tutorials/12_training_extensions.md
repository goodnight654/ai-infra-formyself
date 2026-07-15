# 第 12 章：从单卡 LoRA 到 DDP、QLoRA 与 `torch.compile`

本章面向第一次接触分布式训练和量化训练的读者。我们不会从“运行成功”直接跳到“性能更好”，
而是依次回答三个问题：训练数学是否仍然正确、显存是否真的减少、编译开销是否值得。

对应验收项：G04、G05、G06。正式报告是
`reports/g04_g06_training_extensions_report.md`。

## 1. 学完后你应该能做什么

学完本章，你应该能够：

1. 解释 DDP 为什么每张卡都有一份完整模型，以及梯度在什么时候同步；
2. 区分 compute token/s 与 unique token/s，不把复制 batch 的正确性测试说成扩展性测试；
3. 确认 QLoRA 的 base 真的变成 4-bit `Linear4bit`，而不是只有 YAML 写着 4-bit；
4. 保存并恢复量化 base 上的 LoRA adapter；
5. 分开测量 `torch.compile` 的 wrapper、首次编译和稳态 step；
6. 用同一 batch 的 loss/gradient 误差决定编译路径能否用于训练；
7. 从 JSON artifact 复核结论，而不是相信终端最后一行。

## 2. 前置条件

### 2.1 硬件和目录

本项目正式 G04 使用两张 GPU；G05/G06 使用一张 GPU。先进入目录：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

确认两张卡可见：

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

应该至少看到 GPU 0 和 GPU 1。若只有一张卡，仍可阅读和运行单卡 QLoRA/compile，但不能生成
新的 G04 正式通过证据。

### 2.2 Python 依赖

安装项目及 QLoRA、TRL 参考依赖：

```bash
python -m pip install -e '.[qlora,trl-reference]'
```

检查核心包：

```bash
python - <<'PY'
import torch
import bitsandbytes
import trl
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("bitsandbytes", bitsandbytes.__version__)
print("trl", trl.__version__)
print("gpu_count", torch.cuda.device_count())
PY
```

正式运行使用 bitsandbytes 0.49.2。版本改变后可以重新实验，但不能继续引用旧 artifact 声称新
版本也通过。

### 2.3 为什么当前机器设置 `NCCL_P2P_DISABLE=1`

DDP 依赖 NCCL 做 GPU 间 collective。M0 已经在这台机器上复现默认 P2P/CUMEM 路径首次
collective 超时，并验证禁用 P2P 的稳定回退。因此命令显式设置：

```bash
export NCCL_P2P_DISABLE=1
```

这不是通用的“最佳性能参数”。换机器后应先运行第 1 章的 NCCL 基线，再决定是否保留。

## 3. 先理解共同训练骨架

三条路径都使用同一份 SFT 数据、同一 tokenizer 和相同的 LoRA target：`q_proj`、`v_proj`。
SFT 可以直观理解为：给定前文，让模型预测下一个 token，并只在需要学习的 answer token 上
计算交叉熵。

LoRA 不直接修改冻结的大矩阵 `W`，而是学习两个小矩阵：

```text
W_effective = W_frozen + scale * B @ A
```

这里 `A`、`B` 是 trainable adapter。保存 adapter-only checkpoint 的好处是文件很小；代价是
恢复时必须重新加载完全相同的 base model 与量化配置。

共同入口是：

```bash
python -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/REPLACE_ME.yaml
```

正式矩阵脚本会自动运行 start→checkpoint→resume 两段，并聚合 G04–G06：

```bash
NCCL_P2P_DISABLE=1 python scripts/run_training_extensions.py
```

这个命令会占用两张 GPU，并在 G06 触发一分钟量级的首次 Inductor 编译。不要因终端短时间没有
新输出就重复启动第二份。

## 4. G04：DDP 是怎样工作的

### 4.1 最小直觉

DDP（DistributedDataParallel）在每个进程放一份完整模型。通常一个进程绑定一张 GPU：

```text
rank 0 / GPU 0: model copy -> forward -> backward --+
                                                   +--> all-reduce gradients -> optimizer
rank 1 / GPU 1: model copy -> forward -> backward --+
```

每个 rank 先独立 forward/backward。某个参数的梯度准备好后，DDP 将各 rank 的梯度 all-reduce，
使 optimizer update 前各 rank 得到一致梯度。因此正确实现的各 rank trainable parameter hash 应
一致。

### 4.2 为什么正式正确性测试复制同一个 batch

如果 rank 0 和 rank 1 使用不同样本，DDP 的平均梯度本来就不等于单卡只看其中一个样本的
梯度，loss 也不应逐步相同。为了隔离“DDP wrapper 和同步是否改变数学”这个问题，配置使用：

```yaml
train:
  mode: ddp
  replicate_data_for_correctness: true
```

两卡看到同一 batch 后，平均相同梯度仍是原梯度，所以可以与 Single 逐步比较。

这也解释了两个吞吐定义：

- compute token：每张卡实际处理的 token 总和；复制一份就会计算两次；
- unique token：训练真正看到了多少不同的数据 token；复制 batch 只计一次。

正式结果 compute token/s 从 666.07 增至 1304.86，但 unique token/s 是 652.43，不能说数据
吞吐翻倍。要测试真实 data scaling，必须关闭复制，让各 rank 使用不同 shard，再以固定全局
batch 或固定 tokens 比较。

### 4.3 查看正式配置

```bash
sed -n '1,180p' configs/train/qwen_sft_ddp.yaml
```

关键字段：

- `mode: ddp`：选择真实 PyTorch DDP；
- `batch_size_per_rank: 1`：每个 rank 一次一个样本；
- `nccl_p2p_disable: true`：继承本机 M0 的通信回退；
- `save_every_steps: 2`：第二步保存，随后恢复到第四步；
- `profiler_enabled: true`：记录通信算子时间；
- `lora_dropout: 0.0`：减少正确性对照里的随机差异。

### 4.4 手动运行一段 DDP

```bash
NCCL_P2P_DISABLE=1 python -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_ddp.yaml \
  --max-steps 2
```

`--nproc-per-node=2` 会创建两个 Python 进程。不要再手动为两个进程分别指定 `CUDA_VISIBLE_DEVICES`
；launcher 会提供 `LOCAL_RANK`，训练器据此绑定 GPU。

### 4.5 验证 DDP artifact

```bash
jq '{pass, max_absolute_loss_delta, final_parameter_hash_match,
     rank_hash_pass, resume_pass, single: .single.mean_unique_tokens_per_s,
     ddp: .ddp.mean_unique_tokens_per_s}' \
  artifacts/g04_ddp_training.json
```

正式验收必须同时满足：

- `pass: true`；
- `max_absolute_loss_delta: 0`；
- `final_parameter_hash_match: true`；
- `rank_hash_pass: true`；
- `resume_pass: true`。

只看到 loss 有下降不够，因为 rank 可能已经分叉；只看到 rank hash 一致也不够，因为两边可能
一起从错误 checkpoint 恢复。

## 5. G05：QLoRA 究竟量化了什么

### 5.1 4-bit base 与 BF16 compute 并不矛盾

QLoRA 的 frozen base 权重以 4-bit 保存，矩阵乘法时按块解量化到计算 dtype；adapter 仍用较高
精度训练。因此：

```text
4-bit：主要描述 base weight 的存储
BF16：描述计算时使用的数值类型
LoRA：描述真正更新的参数
```

正式配置：

```yaml
qlora_enabled: true
qlora_quant_type: nf4
qlora_double_quant: true
bf16: true
```

NF4 是为近似正态分布权重设计的 4-bit codebook。double quant 会进一步量化第一层量化所用的
scale，继续减少存储。

### 5.2 安装成功不等于模型真的被量化

只打印 bitsandbytes 版本，不能证明模型加载成 4-bit。KVForge 会遍历 module，统计真实
`Linear4bit` 数量。正式 Qwen 模型为 168 个：

```bash
jq '.actual_linear4bit_modules, .qlora.qlora' \
  artifacts/g05_qlora_training.json
```

预期第二段包含：

```json
{
  "enabled": true,
  "weight_bits": 4,
  "quant_type": "nf4",
  "double_quant": true,
  "compute_dtype": "bfloat16",
  "linear4bit_module_count": 168,
  "bitsandbytes_version": "0.49.2"
}
```

若 `linear4bit_module_count` 为 0，应直接判失败，不能用显存似乎变小作为替代证据。

### 5.3 运行 QLoRA

```bash
python -m kvforge.cli.main train \
  --algorithm sft \
  --config configs/train/qwen_sft_qlora.yaml \
  --max-steps 2
```

正式矩阵还会从 step 2 checkpoint 恢复到 step 4。检查：

```bash
jq '{pass, finite_losses, actual_linear4bit_modules,
     bf16_lora_peak_allocated_bytes, qlora_peak_allocated_bytes,
     peak_allocated_reduction_bytes, rank_hash_pass, resume_pass}' \
  artifacts/g05_qlora_training.json
```

当前实测 peak allocated 从 1,206,623,232 B 降到 667,975,680 B，减少 538,647,552 B。
这只适用于当前模型、batch、sequence length 和 allocator 状态；换模型后要重测。

### 5.4 为什么 QLoRA checkpoint 不能照搬普通 DCP

普通 LoRA checkpoint 过滤出 adapter tensor 后可交给 PyTorch Distributed Checkpoint。当前
bitsandbytes 的 `Params4bit` 还携带 `absmax` 等非普通 tensor 状态，原生 DCP 路径在实际运行
中失败。因此项目为 QLoRA 保存：

```text
trainable adapter tensors
optimizer state
global step / config identity
```

base 4-bit 权重不重复保存。恢复时必须保证：

1. `model.path` 指向同一个 checkpoint；
2. NF4/double-quant/compute dtype 一致；
3. LoRA target、rank 和 alpha 一致；
4. adapter key 集合与 checkpoint 完全匹配。

失败事实保存在 `artifacts/g05_qlora_dcp_failure.json`，不是被静默忽略。

## 6. G06：正确评估 `torch.compile`

### 6.1 三段时间必须分开

`torch.compile(model)` 返回很快不代表编译完成。至少要区分：

1. wrapper time：把 model 包装成 compiled callable；
2. warmup/first compile：第一次看到输入 shape 时 trace、lower、编译 kernel；
3. steady step：图和 kernel 已缓存后的训练 step。

正式结果 wrapper 为 0.458 s，但 numerical probe 的 compile warmup 为 62.54 s。只报告
0.458 s 会严重低估启动成本；只报告稳态 2.57× 也会忽略短任务根本无法摊销编译时间。

粗略的 break-even 计算：

```text
saved_per_step = eager_step - compiled_step
break_even_steps = compile_warmup / saved_per_step
```

使用当前结果约为 `62.54 / (0.04498 - 0.01747) ≈ 2273` 步。四步 smoke 的总耗时显然不会
因 compile 获益；稳态倍数主要证明内核路径可工作。

### 6.2 为什么先比较梯度再更新

optimizer update 会把前一步很小的误差传播到下一步，最终参数文件也可能因浮点归约顺序不同
而逐字节不一致。更可解释的正确性门槛是：

1. 从相同初始参数出发；
2. 使用完全相同的 batch；
3. eager 与 compiled 各做一次 forward/backward；
4. 比较 loss；
5. 比较全部 trainable adapter gradients；
6. 误差通过后再允许 optimizer trajectory。

正式门槛：loss 相对误差不大于 `1e-4`，gradient L2 相对误差不大于 `1e-2`。

### 6.3 为什么正式配置是 FP32

查看配置：

```bash
sed -n '1,180p' configs/train/qwen_sft_g06_compile.yaml
```

可以看到：

```yaml
bf16: false
attention_implementation: eager
torch_compile_enabled: true
torch_compile_backend: inductor
torch_compile_dynamic: true
```

这不是为了“让结果好看”临时改变标准。此前两条 BF16 路径都按相同门槛实测并失败：

- BF16+SDPA dynamic：gradient L2 相对误差约 0.079；
- BF16+eager attention：gradient L2 相对误差约 0.173。

因此 G06 只在 FP32 支持域内完成，BF16 compile 仍标为已知不支持边界。对应失败 artifact：

```bash
jq '{pass, numerical_probe}' artifacts/g06_dynamic_sdpa_gate_failure.json
jq '{pass, numerical_probe}' artifacts/g06_bf16_eager_attention_gate_failure.json
```

### 6.4 查看正式数值结果

```bash
jq '{pass, precision_scope, numerical_probe,
     numerical_probe_tolerances, numerical_probe_pass,
     compile_wrap_s, steady_step_speedup, peak_allocated_bytes,
     final_parameter_hash_match}' \
  artifacts/g06_torch_compile_training.json
```

当前应该看到：

- loss relative error：约 `9.04e-7`；
- gradient L2 relative error：约 `1.05e-5`；
- 96 个 trainable gradient tensor 全部参与比较；
- `numerical_probe_pass: true`；
- `final_parameter_hash_match: false`。

最后一项为 false 并不与通过冲突：本实验预先定义的是数值误差门槛，不是 bitwise identity。
但它必须被展示，不能从 artifact 删除。

## 7. 一键验收与最小检查

完整运行：

```bash
NCCL_P2P_DISABLE=1 python scripts/run_training_extensions.py
```

运行结束后，不用肉眼翻完整 JSON，可先做机器检查：

```bash
for file in \
  artifacts/g04_ddp_training.json \
  artifacts/g05_qlora_training.json \
  artifacts/g06_torch_compile_training.json
do
  jq -e '.pass == true' "$file" || exit 1
done
```

再检查 JSON 是否损坏：

```bash
python -m json.tool artifacts/g04_ddp_training.json >/dev/null
python -m json.tool artifacts/g05_qlora_training.json >/dev/null
python -m json.tool artifacts/g06_torch_compile_training.json >/dev/null
```

最后运行不占 GPU 的回归测试：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q
```

## 8. 常见失败的定位顺序

### 8.1 DDP 启动后卡住

依次检查：

```bash
nvidia-smi
ps -eo pid,ppid,stat,cmd | rg 'torch.distributed|kvforge.cli.main train'
ss -ltnp | rg '29500|torchrun'
```

然后确认命令带 `NCCL_P2P_DISABLE=1`。不要看到卡住就全局 `pkill python`；同一机器可能有其他
训练任务。只清理本次 launcher 的 PID 树。

### 8.2 DDP loss 一致但 checkpoint 里没有 model entry

早期实现按未包装 module 的参数名过滤 DDP state dict，而 DDP wrapper 的 key 带额外层级，
导致 model entry 为 0。当前过滤会先归一化 wrapper key。完整失败样本在
`artifacts/g04_ddp_resume_filter_failure.json`。

### 8.3 QLoRA 报 CPU/CUDA device mismatch

量化 loader 可能自动把 base 放到 CUDA，而新建 LoRA adapter 默认仍在 CPU。检查 adapter 参数：

```python
for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        print(name, parameter.device, parameter.dtype)
```

所有参与同一次 matmul 的 tensor 必须同设备。历史失败见
`artifacts/g05_qlora_adapter_device_failure.json`。

### 8.4 compile 每一步都很慢

优先检查 sequence shape 是否一直变化，以及 `torch_compile_dynamic` 是否为 true。static 图遇到
新 shape 会重新编译。历史 static 失败见 `artifacts/g06_static_compile_gate_failure.json`。

### 8.5 compile 速度快但数值门槛失败

速度不覆盖正确性。检查 artifact 的 loss、gradient 两个误差；分别固定 attention backend、
precision、dynamic shape 后再单变量重测。不要增大 tolerance 直到结果“通过”，除非先给出任务
允许的新误差预算和下游质量验证。

## 9. 实验记录模板

复制下面内容到你自己的实验笔记：

```text
日期：
git commit：
模型 checkpoint/hash：
GPU 与 driver：
torch/CUDA/bitsandbytes 版本：
配置文件：
seed：

DDP world size：
是否 replicate batch：
single/DDP loss 最大误差：
rank hash 是否一致：
resume 是否一致：
compute token/s：
unique token/s：

QLoRA Linear4bit 数量：
quant type/double quant/compute dtype：
BF16 LoRA peak allocated：
QLoRA peak allocated：
resume 是否一致：

compile backend/mode/dynamic：
precision/attention backend：
wrapper/warmup/steady time：
loss relative error：
gradient L2 relative error：
使用的容限：

失败与回退：
不能外推的边界：
artifact 路径：
```

## 10. 练习与自测

1. 为什么复制同一 batch 时 DDP compute token/s 可以翻倍，而 unique token/s 没有翻倍？
2. 如果 QLoRA 的 `Linear4bit` 数量为 0，但显存下降 20%，你能判它通过吗？为什么？
3. compile wrapper 只用 0.4 s，为什么不能把它写成“编译开销 0.4 s”？
4. BF16 compile steady step 更快但 gradient L2 error 超门槛，应优先保留速度还是拒绝配置？
5. adapter-only checkpoint 为什么必须绑定 base model identity？

验收操作：在不看报告结论的前提下，只使用三个正式 JSON 回答以下问题并注明 JSON key：

- DDP 是否数学一致、是否真的提升 unique throughput？
- QLoRA 是否真的量化、节省多少 peak allocated？
- compile 在什么精度支持域通过、warmup 要多久、稳态快多少？

能从 artifact 独立得出这些结论，才算真正完成本章。
