# 从零实现、验证并读懂 Triton Fused GRPO Loss

本章对应 `RL_VLLM.md` 的 G12 / Stretch E12：

```text
PyTorch GRPO Loss vs Triton Fused Loss
```

它不是一篇“复制一段 Triton 代码就算完成”的速记，而是一条从数学、张量形状、GPU 执行、
自定义反向传播、正式性能方法学，到真实 Qwen 训练对齐的完整学习路径。

如果你此前没有接触过强化学习、GRPO、CUDA 或 Triton，可以从头顺序阅读。遇到公式时不要
急着背；每个公式后面都会解释它解决什么问题、输入是什么形状、如何用数字检查。

---

## 0. 本章学完后你应该会什么

完成本章后，你应该能够：

1. 用自己的话解释 policy、log-probability、advantage 和 completion mask；
2. 手算一个 token 的 probability ratio 和 clipping 结果；
3. 解释为什么正 advantage 与负 advantage 的 clip 方向不同；
4. 解释 reverse-KL estimator 的含义和梯度；
5. 读懂 KVForge 的 PyTorch GRPO baseline；
6. 解释 Triton forward kernel 融合了哪些中间操作；
7. 推导 loss 对 current log-prob 的 analytical gradient；
8. 解释 custom `torch.autograd.Function` 怎样连接模型反向传播；
9. 运行 CUDA 单元测试和 8-shape 正式矩阵；
10. 区分首次 JIT 时间、预热 kernel 时间和端到端训练时间；
11. 读懂增量 peak allocated 显存，而不是把它误当整卡显存；
12. 运行 PyTorch/Triton 两条真实 Qwen 单步训练对齐；
13. 用 raw timing、replay、checkpoint hash 和 artifact 证明结果；
14. 定位 dtype、路径、dirty worktree、旧输出和数值误差问题；
15. 清楚说出当前实现没有证明什么。

## 1. 阅读前约定

所有命令默认从以下目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

项目使用既有隔离环境：

```text
../.venv-vllm/bin/python
```

本机 ADS 环境有时会污染 `LD_LIBRARY_PATH`，导致系统 OpenSSL 或 CUDA 依赖加载错误。因此本章
命令统一写成：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python ...
```

含义是只对这一条命令移除 `LD_LIBRARY_PATH`，不会永久修改你的 shell 配置。

看到命令前的 `$` 时不要复制 `$`。本章代码块默认不写 `$`，方便整段复制。

## 2. 先建立一张全局地图

在线 GRPO 的一轮可以先粗略画成：

```text
prompt
  ↓
当前 policy 生成多条 completion
  ↓
reward 函数给每条 completion 打分
  ↓
同一 prompt 内标准化，得到 advantage
  ↓
模型重新计算每个 completion token 的 log-prob
  ↓
GRPO loss 比较 current / old / reference policy
  ↓
loss.backward()
  ↓
optimizer 更新 LoRA 参数
```

G12 只优化其中“GRPO loss 计算 current log-prob 梯度”这一块。

它不优化：

- prompt tokenization；
- vLLM/Transformers rollout；
- reward 计算；
- Qwen forward；
- logits 到 log-softmax 的大词表计算；
- optimizer；
- checkpoint；
- 权重同步；
- KV Cache。

这条范围边界极其重要。内核快 2× 不等于整轮 RL 快 2×。

## 3. 什么是 policy

语言模型在给定前缀后，会为词表中的每个下一个 token 给出概率。

例如前缀是：

```text
2 + 3 =
```

模型可能给出：

```text
P("5") = 0.70
P("4") = 0.10
P("6") = 0.08
其他 token 合计 = 0.12
```

“policy”就是这个条件概率分布。生成第二个 token 时，前缀已经包含第一个生成 token，所以每个
位置都有自己的分布。

在训练代码中，我们通常不保存完整概率，而保存选中 token 的 log-probability：

```text
logp = log(P(selected_token))
```

概率在 `(0,1]`，所以 log-prob 一般不大于 0：

```text
P = 1.0  -> logp =  0
P = 0.5  -> logp ≈ -0.693
P = 0.1  -> logp ≈ -2.303
```

用 log-prob 有三个直接好处：

1. 很小的概率在浮点数中更稳定；
2. 序列概率的连乘可以变成 log-prob 的相加；
3. 新旧 policy 的概率比可写成 log-prob 差的指数。

## 4. current、old 和 reference policy 分别是什么

G12 loss 接收三类 log-prob：

```text
current_log_probs   当前正在求梯度的 policy
old_log_probs       生成这些 rollout 时的 behavior policy
reference_log_probs 可选的冻结参考 policy
```

形状都是：

```text
[batch, tokens]
```

其中 `batch` 不是 prompt 数，而是展开后的 completion 数。

例如：

```text
prompts_per_step = 2
num_generations  = 4
```

则：

```text
batch = 2 × 4 = 8 completions
```

若 pad 后每条 completion 对应 31 个可对齐位置，log-prob shape 就是：

```text
[8, 31]
```

只有 `current_log_probs` 需要梯度。`old`、`reference` 和 advantage 是本轮固定目标。

## 5. 为什么要用 probability ratio

定义：

```text
r = exp(current_logp - old_logp)
```

因为：

```text
exp(log(P_current) - log(P_old))
= exp(log(P_current / P_old))
= P_current / P_old
```

它告诉我们当前 policy 相对 rollout 时的 policy，把这个 token 变得更可能还是更不可能。

三个直观例子：

```text
r = 1.00  概率没有变化
r = 1.20  当前概率是旧概率的 1.2 倍
r = 0.75  当前概率只有旧概率的 75%
```

手算例子：

```text
old_logp     = -2.0
current_logp = -1.8
delta        =  0.2
r            = exp(0.2) ≈ 1.2214
```

## 6. 什么是 advantage

reward 表示 completion 得分，但不同 prompt 的难度和 reward 尺度可能不同。GRPO 在同一 prompt
的多条 generation 内做标准化：

```text
A = (reward - group_mean) / sqrt(group_variance + epsilon)
```

直觉：

```text
A > 0  这条 completion 比同组平均更好
A < 0  这条 completion 比同组平均更差
A ≈ 0  接近同组平均
```

KVForge 的 advantage shape 是：

```text
[batch]
```

一条 completion 的所有有效 token 共用同一个 advantage。kernel 通过 row index 读取对应标量。

假设同一 prompt 的 4 条 reward 为：

```text
[0.0, 1.0, 1.0, 2.0]
```

均值为 1。忽略很小 epsilon 时，标准化后大致是：

```text
[-1.414, 0, 0, 1.414]
```

这不表示最优 completion 的每个 token 都“绝对正确”，只表示它在本组相对更好。

## 7. 为什么要 clipping

如果只最大化：

```text
r * advantage
```

一次更新可能把概率推得过远。PPO/GRPO 使用裁剪：

```text
lower = 1 - epsilon
upper = 1 + epsilon
clipped_r = clamp(r, lower, upper)
```

KVForge 默认：

```text
epsilon = 0.2
lower   = 0.8
upper   = 1.2
```

目标取：

```text
unclipped = r * A
clipped   = clipped_r * A
policy_objective = min(unclipped, clipped)
```

### 7.1 正 advantage 的例子

设：

```text
A = +2
r = 1.5
```

则：

```text
unclipped = 1.5 × 2 = 3.0
clipped   = 1.2 × 2 = 2.4
min       = 2.4
```

好 completion 的概率已经增长超过 20%，目标停止继续奖励这部分增长。

### 7.2 负 advantage 的例子

设：

```text
A = -2
r = 0.5
```

则：

```text
unclipped = 0.5 × -2 = -1.0
clipped   = 0.8 × -2 = -1.6
min       = -1.6
```

因为 loss 最后会取负号，这会阻止坏 completion 的概率一次下降得过多。

### 7.3 为什么不能自己凭直觉改成 max

正负 advantage 会改变乘法不等式方向。统一写成 `min(unclipped, clipped)` 是目标定义的一部分，
不能只看正 advantage 的例子就改成 `max`。

## 8. reverse-KL estimator

启用 reference regularization 时：

```text
d  = reference_logp - current_logp
kl = exp(d) - d - 1
```

它有几个好性质：

```text
d = 0 -> kl = 0
exp(d) >= 1 + d -> kl >= 0
```

因此 current 与 reference 相同时 penalty 为 0，偏离时通常为正。

最终 token objective：

```text
policy_objective - beta * kl
```

最终 token loss：

```text
token_loss = -(policy_objective - beta * kl)
```

`beta=0` 时 kernel 编译为不读取 reference 的分支；不是先计算 KL 再乘 0。

## 9. completion mask 为什么不可省

不同 completion 长度不同，为了组成矩阵需要 pad：

```text
completion A: 5 tokens
completion B: 3 tokens + 2 pad positions
```

mask 可能是：

```text
A: [1, 1, 1, 1, 1]
B: [1, 1, 1, 0, 0]
```

pad 位置不能进入 loss、ratio、KL 或 clip-fraction 统计。

KVForge 先对每一行按有效 token 数求平均，再对 batch 求平均：

```text
row_loss[i] = sum_t(token_loss[i,t] * mask[i,t]) / max(sum_t(mask[i,t]), 1)
loss = mean_i(row_loss[i])
```

这意味着长 completion 不会只因 token 多就获得更大权重。

若一整行 mask 都为 0：

```text
numerator   = 0
denominator = max(0,1) = 1
row_loss    = 0
```

正式矩阵专门包含该边界。

## 10. 先读 PyTorch baseline

文件：

```text
kvforge/rl/grpo.py
```

核心逻辑按顺序是：

```python
log_ratio = current_log_probs - old_log_probs
ratio = torch.exp(log_ratio)
expanded_advantage = advantages.unsqueeze(1)
unclipped = ratio * expanded_advantage
clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * expanded_advantage
policy_objective = torch.minimum(unclipped, clipped)
```

有 reference 时：

```python
ref_delta = reference_log_probs - current_log_probs
kl = torch.exp(ref_delta) - ref_delta - 1.0
```

最后：

```python
token_loss = -(policy_objective - beta * kl)
sequence_denominator = mask.sum(dim=1).clamp_min(1.0)
sequence_loss = (token_loss * mask).sum(dim=1) / sequence_denominator
loss = sequence_loss.mean()
```

这种写法非常适合做权威 baseline：短、清楚、容易由 PyTorch autograd 求导。

## 11. PyTorch baseline 的成本来自哪里

假设 shape 是：

```text
B = 128
T = 4093
elements = 523,904
```

FP32 一个 element 是 4 bytes，所以一个完整矩阵约：

```text
523,904 × 4 = 2,095,616 bytes ≈ 2.00 MiB
```

PyTorch baseline 在 autograd 生命周期中可能保留多个完整矩阵：

```text
log_ratio
ratio
unclipped
clipped
policy_objective
kl
token_loss
以及 backward 所需状态
```

并不是每个 tensor 都一定同时独占新 allocation，PyTorch 也可能复用或优化，但整体 temporary
memory 仍随 `B×T` 增长。

正式 stress case 实测 baseline 增量 peak allocated 为：

```text
23,593,984 bytes
```

Triton 为：

```text
2,100,224 bytes
```

节省：

```text
21,493,760 bytes，约 91.10%
```

## 12. 什么是 Triton

Triton 是用 Python 风格 DSL 编写 GPU kernel 的工具。你仍需要理解：

- GPU 有许多并行 program instance；
- 每个 program 处理一块数据；
- global memory load/store 很贵；
- 尽量在寄存器/片上执行多步运算；
- 非整块尾部需要 mask；
- kernel launch 有固定成本；
- 第一次调用会 JIT 编译。

你不需要先会写 CUDA C++，但必须理解数据怎样分块。

## 13. G12 的 Triton grid

forward 使用二维 grid：

```text
grid = (num_blocks, batch_size)
```

固定：

```text
BLOCK_SIZE = 256
num_blocks = ceil(tokens / 256)
```

程序 ID：

```python
block = tl.program_id(0)
row   = tl.program_id(1)
```

一个 program 负责：

```text
某一 row 的某一个 256-token tile
```

例如 `B=3, T=509`：

```text
num_blocks = ceil(509/256) = 2
grid = (2,3)
总 program instance = 6
```

它们分别处理：

```text
row0 tokens 0..255
row0 tokens 256..508 + tail mask
row1 tokens 0..255
row1 tokens 256..508 + tail mask
row2 tokens 0..255
row2 tokens 256..508 + tail mask
```

## 14. tail mask 怎样防止越界

kernel 生成列索引：

```python
columns = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
valid = columns < num_tokens
```

当 `T=509` 时，第二块索引是 `256..511`，其中 `509..511` 越界。load 使用：

```python
tl.load(ptr + offsets, mask=valid, other=0.0)
```

所以越界 lane 不读内存，并以 0 参与后续计算。最终 reduction 不会把垃圾值写入结果。

为什么正式 shape 常故意选 `127`、`257`、`509`、`2049`、`4093`、`8191`？因为它们不整除
256，能持续覆盖 tail mask，而不是只测试最容易的整块长度。

## 15. forward kernel 逐段阅读

文件：

```text
kvforge/rl/triton_grpo.py
```

### 15.1 读取当前行的 advantage

```python
advantage = tl.load(advantage_ptr + row).to(tl.float32)
```

它是标量，但会广播到 tile 的每个 token lane。

### 15.2 读取 log-prob 和 mask

```python
current = tl.load(current_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
old = tl.load(old_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
mask_values = tl.load(mask_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
```

正式 API 已要求 current 为 FP32，`.to(tl.float32)` 仍让 kernel 运算语义显式。

### 15.3 ratio 与 clip

```python
ratio = tl.exp(current - old)
lower = 1.0 - clip_epsilon
upper = 1.0 + clip_epsilon
clipped_ratio = tl.minimum(tl.maximum(ratio, lower), upper)
```

Triton 没有必要创建一个 Python 可见的完整 ratio tensor。

### 15.4 policy objective

```python
policy_objective = tl.minimum(
    ratio * advantage,
    clipped_ratio * advantage,
)
```

所有值只在当前 program 的 tile 内存活。

### 15.5 compile-time KL 分支

`HAS_KL` 是 `tl.constexpr`：

```python
if HAS_KL:
    ... load reference and compute KL ...
else:
    kl = zeros
```

当 `beta=0` 或没有 reference 时，编译器可以移除 reference load 和 KL 运算。

### 15.6 tile reduction

每个 program 写五个标量 partial：

```text
loss sum
ratio sum
KL sum
clip indicator sum
mask sum
```

输出 shape 是：

```text
[B, ceil(T/256)]
```

而不是 `[B,T]`。

## 16. 为什么还保留一小段 PyTorch reduction

forward kernel 写完 partial 后，Python 侧执行：

```python
row_mask = mask_partials.sum(dim=1)
denominators = row_mask.clamp_min(1.0)
loss = (loss_partials.sum(dim=1) / denominators).mean()
```

metrics 用所有有效 token 的总数归一：

```python
total_mask = row_mask.sum().clamp_min(1.0)
mean_ratio = ratio_partials.sum() / total_mask
mean_kl = kl_partials.sum() / total_mask
clip_fraction = clip_partials.sum() / total_mask
```

这是一种工程折中：最占内存的逐 token 中间计算被融合，最终很小的 reduction 留给 PyTorch，
代码更容易审计。这里没有要求“一个 kernel 完成宇宙中的所有操作”才叫融合。

## 17. 为什么必须自己写 backward

Triton kernel 不是普通 PyTorch tensor 运算图。PyTorch 不知道 kernel 内部执行了 `exp`、`min`
和 `clamp`，所以需要自定义：

```python
class _FusedGRPOLoss(torch.autograd.Function):
    @staticmethod
    def forward(...): ...

    @staticmethod
    def backward(...): ...
```

forward 保存 backward 需要的输入：

```text
current
old
advantages
mask
reference
每行 denominator
```

没有保存完整 ratio、clipped 或 KL tensor，backward kernel 会重新计算必要值。这是典型的
“用少量重算换显存”。

## 18. analytical backward 从头推导

这是本章最需要慢慢读的一节。

### 18.1 ratio 的导数

```text
r = exp(current - old)
```

old 固定，所以：

```text
dr/dcurrent = exp(current-old) = r
```

### 18.2 unclipped objective 的导数

```text
u = r * A
```

advantage 固定：

```text
du/dcurrent = r * A
```

### 18.3 clipped ratio 的导数

```text
cr = clamp(r, lower, upper)
```

在区间内部：

```text
dcr/dcurrent = r
```

在区间外部，clamp 输出常数：

```text
dcr/dcurrent = 0
```

因此：

```text
d(clipped objective)/dcurrent =
    r*A, ratio inside [lower,upper]
    0,   ratio outside
```

### 18.4 min 分支的导数

forward：

```text
policy = min(unclipped, clipped)
```

若 `unclipped < clipped`，使用 `du`。

若 `unclipped > clipped`，使用 `dc`。

两者相等的不可微边界，kernel 取两个候选导数的平均：

```text
0.5 * (du + dc)
```

这与本轮 PyTorch 对照在受测点的 autograd 语义一致，并由随机/边界单测验证。

### 18.5 KL 的导数

```text
d  = reference - current
kl = exp(d) - d - 1
```

因为：

```text
dd/dcurrent = -1
```

所以：

```text
d exp(d)/dcurrent = -exp(d)
d(-d)/dcurrent    = +1
dkl/dcurrent      = 1 - exp(reference-current)
```

### 18.6 token loss 的导数

```text
token_loss = -policy + beta*kl
```

因此：

```text
dtoken_loss/dcurrent = -dpolicy + beta*dkl
```

### 18.7 mask、行平均和 batch 平均

设第 `i` 行有效 token 数为 `D_i`，batch 为 `B`：

```text
loss = (1/B) * sum_i [sum_t mask[i,t]*token_loss[i,t] / D_i]
```

单个 token 的最终梯度：

```text
grad = upstream
     * mask[i,t]
     * (-dpolicy + beta*dkl)
     / (B * D_i)
```

这正是 backward kernel 的结构。

### 18.8 upstream gradient 不能忘

用户可能写：

```python
(loss * 2.5).backward()
```

custom backward 收到 `grad_loss=2.5`。如果 kernel 忽略它，链式法则就错误。G12 的
non-contiguous view 单测同时把 loss 乘 2.5，验证 upstream scaling 能正确穿过 custom function。

## 19. non-contiguous 输入为什么需要测试

模型上游可能产生 view：

```python
current = base[:, ::2]
```

它在内存中不连续。fused API 会：

```python
current = current_log_probs.contiguous()
```

这不会切断 autograd；PyTorch 会把 contiguous copy 的梯度传回原 view，再散射到 base 对应
位置。单元测试比较 PyTorch/Triton 对原始 base 的最终梯度，不只比较 copy 的梯度。

## 20. 为什么 metrics 标记为不可微

返回值是：

```text
loss
mean_ratio
mean_kl
clip_fraction
```

trainer 只对 loss 反向。metrics 用于日志，不应成为另一个训练目标。custom function 调用：

```python
ctx.mark_non_differentiable(mean_ratio, mean_kl, clip_fraction)
```

这样 API 边界更清晰，也避免实现没有必要的 metric gradient。

## 21. 当前 dtype 支持域

Triton backend 要求：

```text
current_log_probs.dtype == torch.float32
```

为什么 base model 明明是 BF16，这仍合理？trainer 的顺序是：

```text
BF16 model forward
  ↓
logits.float()
  ↓
FP32 log_softmax
  ↓
FP32 selected-token log-prob
  ↓
GRPO loss
```

所以模型权重/activation dtype 与 loss 输入 dtype 是两件事。

不要删除 dtype guard 后声称“BF16 也能跑就行”。BF16 `exp` 和 reduction 舍入可能改变 clip
边界与梯度，必须另做正式数值域定义。

## 22. API 的输入检查

两种 backend 共用 `validate_grpo_inputs()`，检查：

- current 与 old shape 相同；
- mask 与 log-prob shape 相同；
- advantage 是 `[batch]`；
- reference shape 相同；
- `0 <= clip_epsilon < 1`；
- `beta >= 0`。

Triton 额外检查：

- current 位于 CUDA；
- current 为 FP32；
- 所有 tensor 在同一 CUDA device；
- old/reference/advantage 不要求梯度。

明确失败比隐式产生错误梯度更安全。

## 23. lazy import 为什么重要

kernel 定义放在带 `lru_cache` 的 `_kernels()` 中：

```python
@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl
    ...
```

只有第一次真正调用 fused backend 时才导入/定义 Triton。这样：

- CPU-only 环境仍可导入 KVForge；
- 默认 PyTorch GRPO 不被 Triton 安装状态影响；
- kernel 定义只构造一次；
- 测试可明确区分 CPU API rejection 与 import failure。

## 24. trainer 如何选择 backend

配置字段：

```yaml
rl:
  grpo_loss_backend: triton
```

合法值：

```text
pytorch
triton
```

`RLConfig` 在加载时拒绝其他字符串。trainer 创建：

```python
GRPOAlgorithm(
    clip_epsilon=config.clip_epsilon,
    beta=config.beta,
    loss_backend=config.grpo_loss_backend,
)
```

每一步结果都记录：

```json
"grpo_loss_backend": "triton"
```

最终 environment 还记录 Triton 版本。不能只从 config 文件名推测实际 backend。

## 25. 先检查环境

运行：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import torch
import triton

print("torch:", torch.__version__)
print("cuda runtime:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("triton:", triton.__version__)
PY
```

本轮正式环境应看到：

```text
torch: 2.11.0+cu129
cuda runtime: 12.9
cuda available: True
gpu: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
triton: 3.6.0
```

版本不同不一定不能运行，但不能直接把本章正式性能数字当成你机器的结果。

## 26. 运行单元测试

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_triton_grpo.py
```

覆盖内容：

- 无 reference KL 的 loss/metrics/gradient；
- 有 reference KL 的 loss/metrics/gradient；
- ragged mask；
- 全零 mask 行；
- backend dispatch；
- non-contiguous view；
- upstream gradient scaling；
- CPU rejection；
- BF16 log-prob rejection。

再运行 mixed-dtype LoRA 和 provenance regression：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_lora.py \
  tests/unit/test_g12_runner.py
```

注意：单元测试通过只能证明覆盖的功能，不是正式性能证据。

## 27. 手工做一个最小 CUDA 对照

以下脚本创建 2×5 tensor：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import torch
from kvforge.rl.grpo import grpo_loss
from kvforge.rl.triton_grpo import fused_grpo_loss

device = torch.device("cuda:0")
old = torch.tensor([
    [-1.0, -1.2, -1.4, -1.6, -1.8],
    [-0.8, -1.0, -1.2, -1.4, -1.6],
], device=device)
base = old + torch.tensor([
    [0.1, -0.1, 0.3, 0.0, -0.2],
    [-0.3, 0.2, 0.0, 0.1, 0.4],
], device=device)
advantage = torch.tensor([1.0, -0.75], device=device)
mask = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1],
], dtype=torch.float32, device=device)
reference = base.detach() - 0.05

def run(fn):
    current = base.clone().requires_grad_(True)
    loss, metrics = fn(
        current,
        old,
        advantage,
        mask,
        reference_log_probs=reference,
        beta=0.01,
    )
    loss.backward()
    return loss.detach(), metrics, current.grad.detach()

p_loss, p_metrics, p_grad = run(grpo_loss)
t_loss, t_metrics, t_grad = run(fused_grpo_loss)

print("loss:", p_loss.item(), t_loss.item())
print("grad max abs:", (p_grad - t_grad).abs().max().item())
for key in p_metrics:
    print(key, p_metrics[key].item(), t_metrics[key].item())
torch.testing.assert_close(t_loss, p_loss, atol=2e-6, rtol=2e-6)
torch.testing.assert_close(t_grad, p_grad, atol=2e-6, rtol=2e-6)
print("PASS")
PY
```

如果输出 `PASS`，说明这个小输入对齐；它仍不能替代 8-shape 正式矩阵。

## 28. 正式矩阵为什么有 8 个 case

配置：

```text
configs/rl/g12_triton_loss.yaml
```

矩阵：

| case | B | T | beta | 目的 |
| --- | ---: | ---: | ---: | --- |
| edge-zero-mask-fp32 | 3 | 7 | 0.07 | 极小、zero row、tail |
| g10-like-fp32 | 8 | 31 | 0 | 接近小 GRPO batch、无 KL |
| typical-kl-fp32 | 32 | 127 | 0.05 | 常见 shape、tail |
| medium-kl-fp32 | 64 | 509 | 0.05 | 约 32K elements、跨 2 tiles |
| long-kl-fp32 | 64 | 2049 | 0.05 | 长序列 |
| stress-kl-fp32 | 128 | 4093 | 0.05 | 最大 elements/显存压力 |
| ragged-no-kl-fp32 | 16 | 257 | 0 | 无 KL、刚越过 tile |
| very-long-kl-fp32 | 16 | 8191 | 0.05 | 最长 token dimension |

只测一个 8×31 shape 会遗漏：

- tile tail；
- 多 tile reduction；
- 显存增长；
- 极长 token dimension；
- beta=0 compile branch；
- zero mask denominator；
- 大 batch grid。

## 29. 正式数值门槛

配置中 FP32 tolerance：

```yaml
tolerances:
  float32:
    loss_atol: 5.0e-6
    metric_atol: 5.0e-6
    gradient_max_atol: 5.0e-6
    gradient_l2_rtol: 1.0e-5
```

为什么同时看 max absolute 和 L2 relative？

- max absolute 能抓住单个 token 的尖锐错误；
- L2 relative 能抓住许多小误差累积成整体方向偏离；
- cosine similarity 是额外诊断；
- loss 相等但 gradient 错误仍会让训练走向不同。

## 30. 正式性能方法

每个 backend/case：

```text
warmup = 10 iterations
timing repeat = 5
iterations per repeat = 100
```

计时单元包含：

```text
loss forward + loss.backward()
```

不包含输入构造。每轮使用 CUDA Event：

```python
start.record()
for ...:
    iteration()
end.record()
end.synchronize()
elapsed = start.elapsed_time(end)
```

CPU 的 `time.perf_counter()` 不能直接可靠测异步 CUDA kernel，除非前后显式 synchronize。

## 31. 正式显存方法

runner 先让输入和 current tensor 常驻，然后：

```text
gc.collect()
torch.cuda.empty_cache()
synchronize
baseline_allocated = memory_allocated
reset_peak_memory_stats
运行一次 forward+backward
peak_allocated = max_memory_allocated
increment = peak - baseline
```

所以表中显存表示：

```text
这次 loss forward/backward 在已有输入之上额外申请多少
```

它不是：

- `nvidia-smi` 整进程显存；
- base 模型显存；
- 输入 tensor 显存；
- CUDA context；
- Triton compiler cache；
- reserved pool 总量。

## 32. 为什么 runner 要求 clean Git

正式结果写入：

```json
"implementation_commit": "..."
```

如果 worktree 有未提交代码，commit 无法唯一恢复实际运行实现。runner 因此检查：

```bash
git status --porcelain
```

非空就拒绝运行。

正确做法：

1. 审查 diff；
2. 运行单测；
3. 提交实现；
4. 确认 worktree clean；
5. 正式运行；
6. 再提交 artifact。

不要为通过检查而丢弃不认识的用户改动。

## 33. 为什么 runner 拒绝覆盖 output

默认路径若已存在，runner 报错：

```text
formal G12 outputs already exist; choose fresh paths
```

这是在防止：

- 失败数据被成功重跑覆盖；
- 不同 commit 的结果混在同一个 JSONL；
- raw 与 aggregate 不一致；
- 只留下最后一次“好看”的结果。

复现时可使用新路径：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_triton_loss_matrix.py \
  --raw-output benchmarks/raw/g12/reproduction/triton_loss_timings.jsonl \
  --output artifacts/g12_reproduction_loss_matrix.json \
  --processed-output benchmarks/processed/g12_reproduction_loss_matrix.json
```

## 34. 权威正式微基准怎样运行

权威矩阵已经生成，不需要为了阅读教程删除它。原始命令是：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_triton_loss_matrix.py
```

成功终端摘要包含：

```json
{
  "pass": true,
  "deployment_gate_pass": true,
  "validation_failures": [],
  "deployment_gate_failures": []
}
```

看到 `pass=true` 还不够，必须同时检查 case 数、raw 行数和 commit。

## 35. 用 jq 读取微基准 artifact

```bash
jq '{
  commit: .implementation_commit,
  pass,
  deployment_gate_pass,
  expected_cases,
  actual_cases,
  validation_failures,
  deployment_gate_failures
}' artifacts/g12_triton_grpo_loss_matrix.json
```

逐 case 查看：

```bash
jq '.records[] | {
  case: .case.name,
  shape: [.case.batch, .case.tokens],
  numeric_pass: .numeric.pass,
  loss_abs: .numeric.loss_abs_error,
  grad_max_abs: .numeric.gradient_max_abs_error,
  speedup: .comparison.forward_backward_speedup,
  memory_saved: .comparison.peak_allocated_savings_bytes
}' artifacts/g12_triton_grpo_loss_matrix.json
```

## 36. 不依赖 jq 的 Python 读取方法

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import json
from pathlib import Path

p = Path("artifacts/g12_triton_grpo_loss_matrix.json")
d = json.loads(p.read_text())
print("commit:", d["implementation_commit"])
print("pass:", d["pass"])
for row in d["records"]:
    print(
        row["case"]["name"],
        "speedup=", round(row["comparison"]["forward_backward_speedup"], 3),
        "memory_saved=", row["comparison"]["peak_allocated_savings_bytes"],
    )
PY
```

## 37. 正式结果怎样解释

8 个 case 的预热 forward+backward 加速：

```text
1.61× 到 2.17×
中位数 2.08×
```

四个大 shape 中位数：

```text
speedup = 2.13×
incremental allocated savings = 5,374,720 bytes
```

stress case：

```text
PyTorch = 0.403 ms
Triton  = 0.189 ms
speedup = 2.13×

PyTorch incremental allocated = 23,593,984 bytes
Triton incremental allocated  =  2,100,224 bytes
savings                       = 21,493,760 bytes
```

注意小 shape 仍加速不代表 kernel launch 没有成本；它只说明在本硬件、本软件和本计时方法中，
fused 路径总和更低。

## 38. raw timing 为什么必须保存

文件：

```text
benchmarks/raw/g12/triton_loss_timings.jsonl
```

应有：

```text
8 cases × 2 backends × 5 repeats = 80 lines
```

检查：

```bash
wc -l benchmarks/raw/g12/triton_loss_timings.jsonl
```

预期：

```text
80 benchmarks/raw/g12/triton_loss_timings.jsonl
```

查看前两行：

```bash
sed -n '1,2p' benchmarks/raw/g12/triton_loss_timings.jsonl
```

每行包含 case、dtype、B、T、numel、beta、backend、repeat 和 milliseconds。aggregate 的均值
可以从 raw 重算，而不是只有一张无法审计的表。

## 39. 第一次调用为什么单列

Triton 第一次遇到 kernel specialization 时要 JIT 编译。本轮第一个 edge case：

```text
PyTorch first call ≈ 0.110 s
Triton first call  ≈ 0.274 s
```

预热后同一 case：

```text
PyTorch ≈ 0.503 ms
Triton  ≈ 0.233 ms
```

两者回答不同问题：

- first call：新进程第一次能多久返回；
- warm CUDA Event：重复训练中 steady-state kernel 多久。

短命 CLI 或只训练一步时，cold cost 可能主导；长期训练时，warm cost更相关。

## 40. 真实训练对齐为什么必要

随机 tensor 测试可能遗漏：

- config 没有真正选择 Triton；
- trainer 把 BF16 log-prob 传进 kernel；
- custom gradient 没有传回 LoRA；
- optimizer 后参数不同；
- rollout/reward 两次运行不一致；
- checkpoint 比较路径错误。

所以 G12 再运行真实 Qwen2.5-0.5B-Instruct 单步 GRPO。

## 41. 两份真实训练配置

文件：

```text
configs/rl/qwen_g12_pytorch.yaml
configs/rl/qwen_g12_triton.yaml
```

主要相同项：

```yaml
rollout_backend: transformers
seed: 20260716
max_steps: 1
prompts_per_step: 2
num_generations: 4
max_completion_len: 24
learning_rate: 0.002
clip_epsilon: 0.2
beta: 0.01
lora_rank: 8
lora_alpha: 16
lora_targets: [q_proj, v_proj]
```

唯一算法变量：

```yaml
grpo_loss_backend: pytorch
```

对比：

```yaml
grpo_loss_backend: triton
```

名称和输出路径当然也不同，防止互相覆盖。

## 42. 真实训练 runner 做了什么

脚本：

```text
scripts/run_g12_training_parity.py
```

流程：

```text
确认 Git clean 且正式输出不存在
  ↓
新进程运行 PyTorch config，1 step
  ↓
保存 log/result/replay/checkpoint hash
  ↓
新进程运行 Triton config，1 step
  ↓
保存 log/result/replay/checkpoint hash
  ↓
加载两个 checkpoint 的 adapter_state
  ↓
比较 replay 语义、loss、reward、96 个 tensor
  ↓
写 aggregate 与 processed 副本
```

每个 backend 都重新加载模型，避免第二个实验继承第一个实验的 GPU 状态或参数。

## 43. 运行真实训练对齐

权威结果已存在。完整重跑应使用新的干净 worktree，因为两份 config 中的训练结果路径固定。

原始命令：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_training_parity.py
```

成功摘要最重要的字段：

```json
{
  "loss": {"abs_error": 2.9802322387695312e-08},
  "reward_mean": {"abs_error": 0.0},
  "rollout_replay_semantic_match": true,
  "adapter": {
    "exact_hash_match": true,
    "max_abs_error": 0.0,
    "l2_relative_error": 0.0
  },
  "failures": [],
  "pass": true
}
```

## 44. 为什么 replay 文件 byte hash 不同但语义相同

两条独立进程的 rollout 内容、token ids 和 reward 相同，但 `latency_s` 是实际墙钟：

```text
PyTorch process: 某个真实 latency
Triton process:  另一个真实 latency
```

因此完整 JSONL byte hash 不同。

runner 保留原始文件，然后只对以下训练语义字段比较：

```text
prompt_index
generation_index
prompt
completion
completion_tokens
token_ids
reward
reward_components
```

正式结果：

```text
byte hash match     = false
semantic match      = true
```

这是诚实结果。不要删除 latency 字段或把两份文件改成相同来制造 byte hash match。

## 45. adapter 对齐为什么看 96 个 tensor

Qwen 24 层，每层注入：

```text
q_proj.lora_A
q_proj.lora_B
v_proj.lora_A
v_proj.lora_B
```

所以：

```text
24 layers × 4 tensors = 96 tensors
```

aggregate 对每个 tensor 保存：

```text
shape
max_abs_error
l2_error
```

还保存整体 trainable parameter hash。正式结果所有误差为 0，hash 完全相同。

只比较最终 loss 不够；不同 gradient/optimizer update 可能恰好有接近的标量 loss。

## 46. 为什么单步 Triton update 更慢

真实结果：

```text
PyTorch update_s = 0.1266 s
Triton update_s  = 0.3887 s
```

Triton 不是“实现失败”，原因是这个实验：

- 每个 backend 是新进程；
- 只运行一步；
- Triton 第一次调用在 update 内 JIT；
- update 还包含模型 backward、gradient clip 和 optimizer。

因此 artifact 明确写：

```json
"single_sample_not_a_performance_gate": true
```

如果要测端到端 steady-state，应另建多 step、明确 warmup、隔离 rollout randomness 的实验，不能
把当前一条 integration step 改名成性能证据。

## 47. mixed-dtype LoRA 失败是怎样发生的

第一次真实训练在 optimizer step 前失败：

```text
expected mat1 and mat2 to have the same dtype,
but got: c10::BFloat16 != float
```

当时：

```text
Qwen frozen base weight = BF16
generation activation   = BF16
LoRA A/B parameter      = FP32
```

训练 log-prob forward 有 autocast，generation probe 不保证有。旧代码直接：

```python
F.linear(inputs_bf16, lora_A_fp32)
```

于是 dtype 不匹配。

## 48. mixed-dtype LoRA 正确修复

当前逻辑：

```python
base_output = self.base(inputs)
adapter_inputs = self.dropout(inputs).to(self.lora_A.dtype)
update = F.linear(F.linear(adapter_inputs, self.lora_A), self.lora_B)
return base_output + update.to(base_output.dtype) * self.scaling
```

逐步理解：

1. frozen base 按 BF16 正常 inference；
2. adapter input 转到 FP32；
3. LoRA A/B 与 input dtype 一致；
4. low-rank update 算完转回 BF16；
5. 与 base output 相加时 dtype 一致；
6. adapter 参数本身继续 FP32；
7. gradient 通过 cast 回传并以 FP32 保存。

回归测试同时验证初始化 B=0 时输出与 base 逐元素相等，以及更新后 A/B gradient 为 FP32。

## 49. provenance 路径失败是怎样发生的

第一次正式微基准跑完 8 个 case 后，写 artifact 前失败：

```text
'configs/rl/g12_triton_loss.yaml' is not in the subpath of
'/home/wenlong/llmads/infra-formyself/kvforge'
```

原因：相对 config path 对绝对 `ROOT` 直接调用 `relative_to()`。

修复：

```text
相对 path
  ↓
ROOT / path
  ↓
resolve 成绝对 path
  ↓
计算 SHA-256
  ↓
再 relative_to(ROOT) 用于 artifact 展示
```

回归测试先 `chdir(tmp_path)`，再传相对 config，证明结果不依赖当前 cwd。

第一次运行没有写 raw/aggregate，因此内存计时全部丢弃。只有修复后从干净 commit 重跑的 80 行
raw 才是权威证据。

## 50. 验收已提交 artifact

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/correctness/test_g12_artifact.py
```

测试会检查：

- 正式矩阵 commit；
- 8 个 case 完整；
- 数值门、速度门、显存门；
- 80 行 raw timing；
- 每个 case/backend 恰好 5 repeat；
- artifact 与 processed 逐字节相同；
- 两份训练 log/replay/result 的 hash；
- 每份 replay 8 行；
- replay 语义一致；
- 96 个 adapter tensor 一致；
- 两次失败记录确实 `formal_result=false`；
- 失败日志和 partial policy 文件 hash 没有漂移。

## 51. 查看真实训练证据

核心 aggregate：

```bash
jq '{
  implementation_commit,
  pass,
  validation_failures,
  loss: .comparison.loss,
  reward: .comparison.reward_mean,
  semantic_replay: .comparison.rollout_replay_semantic_match,
  adapter_exact: .comparison.adapter.exact_hash_match,
  adapter_max_abs: .comparison.adapter.max_abs_error,
  adapter_l2_relative: .comparison.adapter.l2_relative_error,
  tensor_count: (.comparison.adapter.per_tensor | length)
}' artifacts/g12_triton_training_parity.json
```

查看 backend 是否真的落在 step result：

```bash
jq '.records[] | {
  backend,
  step_backend: .result.steps[0].grpo_loss_backend,
  git_commit: .result.git_commit,
  triton_version: .result.environment.triton,
  checkpoint_sha256,
  replay_sha256,
  log_sha256
}' artifacts/g12_triton_training_parity.json
```

## 52. Artifact 目录关系

```text
artifacts/
├── g12_triton_grpo_loss_matrix.json
├── g12_triton_training_parity.json
├── g12_relative_config_provenance_failure.json
├── g12_training_attempt1_lora_dtype_failure.json
└── g12/training/
    ├── pytorch-policy.json
    ├── triton-policy.json
    ├── pytorch/<result>.json
    └── triton/<result>.json

benchmarks/
├── processed/
│   ├── g12_triton_grpo_loss_matrix.json
│   └── g12_triton_training_parity.json
└── raw/g12/
    ├── triton_loss_timings.jsonl
    ├── training/
    │   ├── pytorch-rollouts.jsonl
    │   ├── triton-rollouts.jsonl
    │   └── logs/{pytorch,triton}.log
    └── training_attempt1_lora_dtype_failure/logs/pytorch.log
```

`outputs/g12/` 的 checkpoint 二进制被 `.gitignore` 排除。aggregate 保存运行时文件 hash，并把
adapter 逐 tensor 比较固化为可提交 JSON；复现时会重新生成 checkpoint。

## 53. 常见故障一：CUDA 不可用

症状：

```text
formal G12 requires CUDA
```

检查：

```bash
nvidia-smi
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -c \
  'import torch; print(torch.cuda.is_available(), torch.version.cuda)'
```

定位顺序：

1. 主机是否能看到 GPU；
2. 当前 Python 是否为 `.venv-vllm`；
3. PyTorch 是否 CUDA build；
4. 是否有进程占满显存；
5. 环境库路径是否污染。

不要用 CPU 单测代替正式 Triton GPU 结果。

## 54. 常见故障二：找不到 Triton

症状：

```text
ModuleNotFoundError: No module named 'triton'
```

先确认解释器：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import sys
print(sys.executable)
import triton
print(triton.__version__)
PY
```

不要立即向系统 Python 安装包。项目正式环境是隔离 venv；错误解释器比缺包更常见。

## 55. 常见故障三：requires float32

症状：

```text
Triton GRPO loss requires float32 log-probs
```

检查调用点：

```python
print(current_log_probs.dtype)
```

在 KVForge trainer 中应由 `logits.float()` 产生 FP32 log-prob。如果你改写 trainer 使它输出
BF16，不要简单 `.float()` 掩盖设计变化；先确认 baseline/性能/显存实验要比较的真正 dtype。

## 56. 常见故障四：固定输入 requires_grad

症状：

```text
old/reference log probabilities and advantages must be fixed inputs
```

正确语义：

```python
old = old.detach()
reference = reference.detach()
advantages = advantages.detach()
```

如果你的算法确实需要对 reference 或 advantage 求梯度，当前 fused backward 不支持；需要重新
推导并实现，而不是绕过 guard。

## 57. 常见故障五：dirty worktree

症状：

```text
formal G12 requires a clean implementation commit
```

检查：

```bash
git status --short
git diff --check
```

如果改动属于你：审查、测试、提交。

如果改动来源不明：不要 reset/checkout，先确认所有者和范围。

正式 provenance 必须指向实际可恢复的 commit。

## 58. 常见故障六：正式输出已存在

症状：

```text
formal G12 outputs already exist
```

安全选择：

- 用新的显式 output path 做 reproduction；
- 新建干净 worktree 重跑完整正式路径；
- 若是未完成的新尝试，先把失败目录改名并建立 failure artifact。

不要直接覆盖权威 artifact。

## 59. 常见故障七：数值误差突然变大

定位顺序：

1. loss 还是 gradient 先失败；
2. 只有 beta>0 失败吗；
3. 只有负 advantage 失败吗；
4. 只有 ratio 超出 clip 区间失败吗；
5. 只有全零/ragged mask 失败吗；
6. backward 是否除以每行 denominator 和 batch；
7. KL 导数符号是否写成 `1-exp(reference-current)`；
8. upstream grad 是否乘入；
9. tail lane 是否被 mask；
10. current/old 是否在同一 dtype/device。

建议先缩成 1×3 手工 tensor，打印 PyTorch 分支选择，再回到大矩阵。

## 60. 常见故障八：Triton 没有加速

先问计时口径：

- 是否包含第一次 JIT；
- 是否 warmup；
- 是否 CUDA Event；
- 是否每次都创建输入；
- 是否同步；
- shape 是否小到 launch overhead 主导；
- GPU 是否有其他进程；
- 是否拿 forward-only 与 forward+backward 比；
- 两个 backend 是否都真的执行 backward。

“没有加速”可以是有效负结果。不要为了过门槛减少 baseline 工作或漏掉 Triton 编译之外的必要
操作。

## 61. 常见故障九：显存数字是 0 或不稳定

检查：

- 是否在测量前 `reset_peak_memory_stats`；
- baseline 是否在输入创建后读取；
- 是否 synchronize；
- allocator 是否复用已有 block；
- 比较的是 allocated 还是 reserved；
- current.grad 是否清空；
- 上一次 backend 的 tensor 是否仍被引用。

allocated 与 reserved 是不同口径。正式部署门使用增量 peak allocated，并把限制写进 artifact。

## 62. 常见故障十：训练 replay 不逐字节相同

先 diff：

```bash
diff -u \
  benchmarks/raw/g12/training/pytorch-rollouts.jsonl \
  benchmarks/raw/g12/training/triton-rollouts.jsonl | sed -n '1,80p'
```

若只差 `latency_s`，语义仍可相同。

若 completion、token_ids 或 reward 不同，则检查：

- seed 是否一致；
- 模型初始 LoRA 是否一致；
- sampling 配置是否一致；
- 实验是否各用全新进程；
- 一个 backend 是否继承了另一个的 checkpoint；
- dataset slice 是否相同。

不要把真正的 token/reward 差异排除在 semantic comparison 外。

## 63. 常见故障十一：LoRA BF16/FP32 mismatch

查看 stack trace 是否落在：

```text
LoRALinear.forward
F.linear(... inputs ..., lora_A)
```

检查：

```python
print(inputs.dtype)
print(self.base.weight.dtype)
print(self.lora_A.dtype, self.lora_B.dtype)
```

当前正确边界是：base 可 BF16、adapter 参数 FP32、adapter 分支显式转换。不要把 LoRA 参数全部
改为 BF16 作为无证据的快捷修复，因为这会改变 optimizer 数值语义。

## 64. 常见故障十二：OOM

先缩小：

```text
batch
tokens
是否启用 reference KL
```

同时确认不是模型或其他进程占显存：

```bash
nvidia-smi
```

微基准输入很小于整模型，但 stress case仍会构造 baseline intermediates。不要在 OOM 后只删除
baseline case却保留 Triton case；那将失去公平 A/B。

## 65. 如何新增一个 shape

在新的 reproduction config 中添加：

```yaml
- name: my-shape-fp32
  batch: 48
  tokens: 1023
  dtype: float32
  beta: 0.05
```

选择 shape 时说明它覆盖什么边界：

- 是否跨 tile；
- 是否是实际 workload；
- 是否达到显存压力；
- 是否有 KL；
- 是否需要 zero row。

新增 shape 后不要只看速度；数值和梯度必须先通过。

## 66. 如何安全尝试其他 BLOCK_SIZE

当前固定：

```text
BLOCK_SIZE = 256
```

若比较 128/256/512：

1. 不要在同一正式 artifact 中偷偷换值；
2. 每个值独立配置/commit；
3. 清理或隔离 Triton cache；
4. 对全部 shape 重跑数值；
5. 保持 warmup/repeat 相同；
6. 比较性能和 partial memory；
7. 报告 tail 比例和 register/occupancy 可能影响；
8. 选择应基于多 shape，不只挑一个最好 case。

## 67. 如何扩展 BF16 log-prob 支持

这是未来工作，不是删除 guard。

至少需要：

1. 明确 PyTorch BF16 baseline 在哪些算子保持 BF16；
2. 明确 Triton 内部用 FP32 还是 BF16 `exp`；
3. 定义 loss/metric/gradient tolerance；
4. 覆盖 clip 边界附近的离散舍入；
5. 覆盖大负 log-prob 差的 underflow/overflow；
6. 真实 trainer 改为 BF16 log-prob；
7. 比较速度和显存是否真的值得；
8. 报告与 FP32 trainer 的优化轨迹差异。

## 68. 如何扩展 end-to-end 性能实验

若要回答“整个 GRPO step 是否加速”，应另建实验：

```text
同一模型
同一固定 replay（避免生成差异）
同一初始 checkpoint
多 optimizer step
前 N step 明确作为 warmup
后 M step 计量
每 backend 多个全新进程 repeat
记录 model forward/backward、loss、optimizer 分段时间
记录峰值显存和 compile cache
验证最终 adapter 数值
```

预计 loss kernel 只占整步一部分，所以 Amdahl 定律会限制总加速：

```text
total_speedup = 1 / ((1-p) + p/kernel_speedup)
```

若 loss 占总时间 `p=0.1`，kernel 2×：

```text
total_speedup = 1 / (0.9 + 0.1/2) ≈ 1.053×
```

这就是为什么报告不把 2× kernel 写成 2× training。

## 69. 实验记录模板

每次自定义实验至少记录：

```text
实验名称：
日期/UTC：
Git commit：
Git clean：是/否
Python：
PyTorch：
Triton：
CUDA：
GPU：
driver：
配置 path + SHA-256：
kernel source SHA-256：
case 列表：
dtype：
warmup：
iterations/repeat：
repeats：
计时口径：
显存口径：
数值 tolerance：
raw artifact：
processed artifact：
失败项：
支持域：
不能外推：
```

## 70. 初学者练习一：手算 ratio

给定：

```text
old_logp = -1.5
current_logp = -1.3
```

问题：ratio 大于还是小于 1？

解：

```text
delta = -1.3 - (-1.5) = 0.2
ratio = exp(0.2) ≈ 1.2214 > 1
```

当前 policy 提高了该 token 概率。

## 71. 初学者练习二：正 advantage clip

给定：

```text
epsilon = 0.2
ratio = 1.4
advantage = 1.5
```

解：

```text
clipped ratio = 1.2
unclipped = 1.4 × 1.5 = 2.1
clipped   = 1.2 × 1.5 = 1.8
objective = min(2.1,1.8) = 1.8
```

## 72. 初学者练习三：负 advantage clip

给定：

```text
ratio = 0.6
advantage = -1.5
```

解：

```text
clipped ratio = 0.8
unclipped = 0.6 × -1.5 = -0.9
clipped   = 0.8 × -1.5 = -1.2
objective = min(-0.9,-1.2) = -1.2
```

## 73. 初学者练习四：mask 行平均

给定 token loss：

```text
[1.0, 2.0, 100.0, 100.0]
```

mask：

```text
[1,1,0,0]
```

解：

```text
row loss = (1+2)/2 = 1.5
```

pad 位置的 100 完全不应影响结果。

## 74. 进阶练习一：推导 KL 梯度

从：

```text
kl = exp(reference-current) - (reference-current) - 1
```

推导 current 的导数。

答案：

```text
dkl/dcurrent = -exp(reference-current) + 1
             = 1 - exp(reference-current)
```

## 75. 进阶练习二：计算 partial shape

给定：

```text
B=64
T=2049
BLOCK_SIZE=256
```

解：

```text
num_blocks = ceil(2049/256) = 9
partial shape = [64,9]
每一种 partial 元素数 = 576
五种 partial 元素数 = 2880
```

对比完整 `[64,2049]`：

```text
完整元素数 = 131,136
```

## 76. 进阶练习三：Amdahl 定律

假设 loss kernel 占 step 20%，kernel 加速 2.1×。

```text
total = 1 / (0.8 + 0.2/2.1)
      ≈ 1.117×
```

即整步理论最大约提升 11.7%，远小于 2.1×。

## 77. 进阶练习四：设计一个错误注入

尝试在临时分支把 KL gradient 错写为：

```text
exp(reference-current) - 1
```

预测：

- beta=0 case仍通过；
- beta>0 的 gradient comparison 失败；
- forward loss可能仍完全相同；
- 这证明只验 loss 不够。

做完请恢复临时分支，不要污染正式实现或 artifact。

## 78. 自测问题

在看答案前先口头回答：

1. 为什么 current/old 比值用 `exp(logp difference)`？
2. advantage shape 为什么是 `[B]` 而不是 `[B,T]`？
3. zero-mask row 为什么不会 NaN？
4. beta=0 时为什么不应读取 reference？
5. Triton forward 为什么写 partial 而不是完整 token loss？
6. backward 为什么要乘 upstream gradient？
7. 为什么只给 current 返回梯度？
8. 为什么 BF16 base 不代表 BF16 loss？
9. 为什么 first-call wall time 与 warm CUDA Event 都要保存？
10. 为什么 replay byte hash 不相同仍可训练语义一致？
11. 为什么单步 Triton update 变慢不推翻微基准？
12. 为什么 checkpoint 参数状态比只看 loss 更强？

## 79. 自测答案要点

1. 因为 `exp(log Pc - log Po)=Pc/Po`。
2. 同一 completion 的 reward/advantage 标量广播给其有效 token。
3. numerator 为 0，denominator clamp 到 1。
4. 节省 reference load/exp，且语义上 KL 权重为 0。
5. 减少完整 `[B,T]` 中间 tensor 和 global memory traffic。
6. 链式法则允许上游对 loss 缩放或组合。
7. old/reference/advantage 是固定 behavior/target 输入。
8. trainer 把 BF16 logits 转为 FP32 后做 log-softmax。
9. 一个表示 cold/JIT，一个表示 steady-state kernel。
10. 独立进程的真实 `latency_s` 不同，核心 token/reward 字段相同。
11. 单步包含首次 JIT 和整个 model/optimizer，不是预热 kernel 口径。
12. 相近 loss 不保证 gradient 和 optimizer 后参数相同。

## 80. G12 最终验收清单

你可以逐项检查：

- [x] 有真正 Triton forward kernel；
- [x] 有 analytical backward kernel；
- [x] 有 PyTorch baseline；
- [x] config 可选 backend；
- [x] trainer step/result 记录实际 backend；
- [x] 无 KL 与有 KL 数值对齐；
- [x] zero mask、ragged、tail、长序列覆盖；
- [x] non-contiguous/upstream gradient 覆盖；
- [x] CPU/BF16/固定输入 API 边界；
- [x] 8-shape 正式 CUDA 矩阵；
- [x] 5 个 raw timing repeat；
- [x] 预热 forward+backward 性能；
- [x] 增量 allocated 显存；
- [x] clean commit 和 source hash；
- [x] 真实 Qwen 两条全新进程；
- [x] rollout/reward 语义一致；
- [x] 96 个 LoRA tensor 完全一致；
- [x] first-call 与 warm 性能分开；
- [x] 两次失败证据未覆盖；
- [x] artifact correctness 自动测试；
- [x] 报告和本零基础教程。

## 81. 术语表

`policy`

: 给定上下文后，对下一个 token 的概率分布。

`log-probability`

: 选中 token 概率的自然对数。

`behavior policy`

: 实际生成 rollout 的 policy；对应 old log-prob。

`reference policy`

: 用于 KL 约束的冻结参考模型。

`advantage`

: 一条 completion 相对同 prompt 组平均的好坏信号。

`completion mask`

: 标出哪些 token 位置是真实 completion，哪些是 pad/无效位置。

`PPO clipping`

: 限制单次 policy ratio 改变带来的优化激励。

`reverse-KL estimator`

: 当前 GRPO 使用的非负参考偏离估计。

`fusion`

: 在一个 GPU kernel 内完成多步逐元素运算，减少中间 tensor 和 launch/traffic。

`tile`

: 一个 Triton program instance 处理的数据块。

`tail mask`

: 保护最后一个不完整 tile 不越界。

`partial reduction`

: 每个 tile 先输出局部和，再合成最终标量。

`custom autograd`

: 显式告诉 PyTorch 自定义算子的 forward 和 backward。

`JIT`

: 第一次调用时按 shape/constexpr 编译 kernel。

`warmup`

: 正式计量前执行若干次，让编译和一次性初始化完成。

`CUDA Event`

: GPU 时间线上的计时对象，适合测异步 kernel。

`allocated memory`

: PyTorch allocator 当前实际分给 live tensor 的显存。

`reserved memory`

: PyTorch allocator 向 CUDA 保留的内存池，可能大于 live allocated。

`provenance`

: 让结果可追溯到 commit、配置、源码 hash、依赖和硬件的信息。

## 82. 代码与证据入口

实现：

- `kvforge/rl/triton_grpo.py`；
- `kvforge/rl/grpo.py`；
- `kvforge/rl/config.py`；
- `kvforge/rl/trainer.py`；
- `kvforge/train/lora.py`。

配置：

- `configs/rl/g12_triton_loss.yaml`；
- `configs/rl/qwen_g12_pytorch.yaml`；
- `configs/rl/qwen_g12_triton.yaml`。

runner：

- `scripts/run_g12_triton_loss_matrix.py`；
- `scripts/run_g12_training_parity.py`。

测试：

- `tests/unit/test_triton_grpo.py`；
- `tests/unit/test_lora.py`；
- `tests/unit/test_g12_runner.py`；
- `tests/correctness/test_g12_artifact.py`。

报告与证据：

- `reports/g12_triton_grpo_loss_report.md`；
- `artifacts/g12_triton_grpo_loss_matrix.json`；
- `artifacts/g12_triton_training_parity.json`；
- `benchmarks/raw/g12/`。

## 83. 下一步学习路线

掌握本章后，可以继续：

1. G13：LoRA adapter-only sync 与 full merged-weight sync 已完成，见第 19 章；
2. 多 step 固定 replay 的 end-to-end loss backend 性能；
3. Triton autotune 不同 tile/warp 配置；
4. BF16/FP16 log-prob 的独立数值域；
5. 用 profiler 分解 model forward、log-softmax、loss 和 optimizer；
6. 把 kernel cache cold/warm 也纳入部署启动方法学。

每个扩展都要保持同样的顺序：

```text
先定义语义
  ↓
建立清晰 baseline
  ↓
实现优化
  ↓
数值/梯度先过门
  ↓
再测性能与显存
  ↓
接入真实训练
  ↓
保留失败和边界
```

至此，你已经从概率比和 advantage 出发，走完了一个可审计 Triton GRPO loss 的数学、实现、
验证、性能和真实训练闭环。
