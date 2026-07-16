# G12 / E12 Triton Fused GRPO Loss 验收报告

日期：2026-07-16

核心实现 commit：`e7d12796e2b865a065e46342a20e571ded56e6f2`

正式微基准 commit：`ea2b4885db2605ec26cdbab4c3cf5eab5db4b5e9`

正式真实训练对齐 commit：`a168875d7c3b31100a5921d0c47c466375613e15`

## 结论

G12 / E12 已完成代码、CUDA 数值验证、预热性能与显存矩阵、真实 Qwen GRPO 集成对齐、
失败实验审计和自动证据测试。

正式微基准覆盖 8 种 `[batch, tokens]` 形状、带/不带 reverse-KL、非整 tile 长度、超长序列
以及全零 mask 行。PyTorch 与 Triton 的最坏误差为：

- loss 绝对误差：`2.9802322387695312e-08`；
- metric 绝对误差：`1.1920928955078125e-07`；
- current log-prob 梯度最大绝对误差：`1.4901161193847656e-08`；
- 梯度 L2 相对误差：`8.252548781025042e-08`；
- 最小梯度余弦相似度：`0.9999998211860657`。

全部数值门槛通过。预热后的 fused forward + analytical backward 在 8 种形状上均更快，
加速范围为 `1.61×–2.17×`，中位数为 `2.08×`。四个至少 32K token-element 的大形状中位
加速为 `2.13×`，增量 peak allocated 显存节省中位数为 `5,374,720 bytes`。

这不是端到端 GRPO 加速声明。真实训练只运行一个 optimizer step，Triton 进程包含首次 JIT
编译，单步 update 反而是 `0.389 s`，PyTorch 为 `0.127 s`。该单样本只负责集成正确性，不进入
性能 gate。真实性能结论只来自显式 warmup 后、CUDA Event 计时的内核矩阵。

真实 Qwen2.5-0.5B-Instruct 对齐使用两条全新进程、同一 seed、同一 2 个 prompt × 4 个
generation 和同一 reward。两种 backend 的：

- 8 条 rollout 的 prompt、completion、token ids、reward 和 reward components 完全相同；
- loss 绝对误差为 `2.9802322387695312e-08`；
- reward mean 完全相同；
- 96 个 LoRA tensor 的最大绝对误差和 L2 误差全部为 `0`；
- 最终 trainable-parameter SHA-256 完全相同。

因此 G12 的结论是：当前 FP32 log-prob 支持域内，Triton fused loss 与 PyTorch 基准数值一致，
可在内核级减少临时张量和延迟，并已接入真实 GRPO 更新；没有声称 BF16 log-prob、任意输入
可求导、首次调用或端到端 RL workload 都会加速。

## 验收范围

`RL_VLLM.md` 对 E12 的直接要求是比较 PyTorch GRPO Loss 与 Triton Fused Loss。
`RL_VLLM_COMPLIANCE.md` 将完成证据细化为：

1. PyTorch/Triton 数值误差；
2. 速度；
3. 显存；
4. 形状覆盖；
5. 真正的实现、测试、raw artifact、报告和零基础教程。

本轮还增加真实 Qwen 单步训练对齐，因为只在随机 tensor 上匹配并不能证明 trainer 配置、
autograd、LoRA optimizer 和 checkpoint 路径确实使用了 Triton backend。

## GRPO 目标与融合边界

对于 completion `i` 的 token `t`，当前与行为策略的概率比为：

```text
r[i,t] = exp(current_logp[i,t] - old_logp[i,t])
```

裁剪目标为：

```text
u[i,t] = r[i,t] * advantage[i]
c[i,t] = clamp(r[i,t], 1-epsilon, 1+epsilon) * advantage[i]
policy_objective[i,t] = min(u[i,t], c[i,t])
```

启用 reference policy 时使用非负 reverse-KL estimator：

```text
d[i,t] = reference_logp[i,t] - current_logp[i,t]
kl[i,t] = exp(d[i,t]) - d[i,t] - 1
```

token loss 为：

```text
token_loss[i,t] = -(policy_objective[i,t] - beta * kl[i,t])
```

每条 completion 先按自己的有效 mask token 数取平均，再在 batch 上取平均。全零 mask 行的
分母用 1 截断，所以该行贡献 0，不产生除零或 NaN。

PyTorch baseline 会构造 `ratio`、expanded advantage、unclipped、clipped、policy objective、
KL 和 token loss 等完整 `[B,T]` 中间张量。Triton forward 把以下操作合入一个 tile kernel：

- 读取 current/old/reference log-prob、advantage 和 mask；
- 计算 ratio 与 PPO clip；
- 可选计算 reverse-KL；
- 计算 token loss；
- 对 loss、ratio、KL、clip indicator 和 mask 做 tile 内 reduction。

kernel 只写 `[B, ceil(T/256)]` 的五组 partial reduction，不写完整大小的中间结果。随后少量
PyTorch reduction 把 partial 合成标量 loss 和 metrics。

backward 不是让 PyTorch 对 forward 中间图自动求导，而是第二个 Triton kernel 直接计算
`d(loss)/d(current_logp)`。old/reference log-prob 和 advantage 在 trainer 中本来就是固定输入，
因此 fused API 明确拒绝它们带 `requires_grad=True`。metrics 被标记为不可微；唯一返回梯度的
输入是 current log-prob。

## 代码集成

核心文件：

- `kvforge/rl/triton_grpo.py`：lazy Triton kernels、自定义 autograd forward/backward；
- `kvforge/rl/grpo.py`：公共输入校验和 backend dispatch；
- `kvforge/rl/config.py`：`grpo_loss_backend: pytorch|triton`；
- `kvforge/rl/trainer.py`：真实训练使用配置选择 backend，并在 step/result 中记录；
- `configs/rl/g12_triton_loss.yaml`：正式微基准矩阵；
- `configs/rl/qwen_g12_{pytorch,triton}.yaml`：真实训练 A/B；
- `scripts/run_g12_triton_loss_matrix.py`：数值、性能、显存和 provenance runner；
- `scripts/run_g12_training_parity.py`：两条全新真实训练进程和 checkpoint 对齐；
- `tests/unit/test_triton_grpo.py`：CUDA 单元数值与 API 边界；
- `tests/correctness/test_g12_artifact.py`：正式 artifact/raw/hash 互相追溯。

Triton 只在真正选择该 backend 时 lazy import。CPU-only 用户导入 `kvforge.rl` 不需要安装或
初始化 Triton，PyTorch 默认路径也不受影响。

trainer 在模型输出后先将 logits 转为 FP32，再执行 log-softmax：

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(**batch, use_cache=False).logits[:, :-1, :].float()
return torch.log_softmax(logits, dim=-1).gather(...)
```

所以 fused loss 的实际输入是 FP32 log-prob。API 显式拒绝 BF16 log-prob，而不是用宽松误差
阈值把不同 `exp` 舍入口径包装成等价。冻结 base model 仍然是 BF16，不等于 loss 输入也是
BF16。

## 正式微基准方法

硬件与软件：

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| GPU compute capability | 12.0 |
| GPU memory | 101,971,722,240 bytes |
| PyTorch | 2.11.0+cu129 |
| CUDA runtime | 12.9 |
| Triton | 3.6.0 |
| seed | 20260716，加 case index × 101 |
| tile | 256 tokens |
| warmup | backend/case 各 10 次 |
| timing | 每 repeat 100 次 forward+backward |
| repeats | backend/case 各 5 轮 |

runner 在启动时要求：

- CUDA 可用；
- Git worktree 干净；
- output/raw/processed 路径不存在；
- 至少 6 种 shape；
- 至少 3 个 timing repeat；
- 所有正式 dtype 都在显式支持列表内。

每个 case 的执行顺序为：

1. 固定 seed 构造 old/current/reference log-prob、advantage 和 ragged mask；
2. 分别执行一次 PyTorch 和 Triton 首次调用，记录 wall time 与完整梯度；
3. 比较 loss、4 个 metric 和 current-log-prob gradient；
4. 每个 backend warmup 10 次；
5. 用 CUDA Event 做 5×100 次 forward+backward 计时；
6. 清理缓存并以输入 tensor 常驻后的 allocated memory 为 baseline；
7. 运行一次 forward+backward，记录增量 max allocated/reserved；
8. 保存每个 repeat 的 raw timing 行。

CUDA Event 计时不包含 CPU 启动、Python import 或第一次 JIT。第一次调用 wall time单列，不能
和预热数据混为一谈。显存指标是 PyTorch CUDA allocator 的增量 allocated bytes；不包含编译器
cache、driver allocation 或输入 tensor 本身。

## 形状和数值结果

| case | B×T | beta | 特殊边界 | loss abs | grad max abs | grad L2 rel |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| edge-zero-mask-fp32 | 3×7 | 0.07 | 全零 mask 行、tail tile | 0 | 1.49e-8 | 8.25e-8 |
| g10-like-fp32 | 8×31 | 0 | 小型、无 KL | 0 | 1.86e-9 | 2.82e-8 |
| typical-kl-fp32 | 32×127 | 0.05 | 常见非整 tile | 2.98e-8 | 9.31e-10 | 5.66e-8 |
| medium-kl-fp32 | 64×509 | 0.05 | 约 32K elements | 7.45e-9 | 1.16e-10 | 7.33e-8 |
| long-kl-fp32 | 64×2049 | 0.05 | 长序列、tail | 7.45e-9 | 5.82e-11 | 7.50e-8 |
| stress-kl-fp32 | 128×4093 | 0.05 | 最大 batch/element 数 | 1.12e-8 | 1.46e-11 | 7.70e-8 |
| ragged-no-kl-fp32 | 16×257 | 0 | 跨 tile、无 KL | 0 | 9.31e-10 | 7.72e-8 |
| very-long-kl-fp32 | 16×8191 | 0.05 | 最长 token dimension | 1.49e-8 | 1.09e-11 | 7.17e-8 |

所有 case 都使用不同长度和起点的有效 mask，不是全一矩阵。`edge-zero-mask-fp32` 还包含一个
没有任何 completion token 的行，验证 denominator clamp 和 backward 都输出有限值。

正式 tolerance：

```text
loss_atol            = 5e-6
metric_atol          = 5e-6
gradient_max_atol    = 5e-6
gradient_l2_rtol     = 1e-5
```

实测最坏误差比门槛低两个数量级以上。

## 预热性能与显存结果

| case | elements | PyTorch ms | Triton ms | speedup | PyTorch alloc | Triton alloc | 节省 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edge-zero-mask-fp32 | 21 | 0.503 | 0.233 | 2.16× | 8,704 B | 6,656 B | 2,048 B |
| g10-like-fp32 | 248 | 0.373 | 0.231 | 1.61× | 12,288 B | 6,656 B | 5,632 B |
| typical-kl-fp32 | 4,064 | 0.428 | 0.214 | 2.00× | 186,880 B | 20,992 B | 165,888 B |
| medium-kl-fp32 | 32,576 | 0.399 | 0.186 | 2.14× | 1,471,488 B | 135,168 B | 1,336,320 B |
| long-kl-fp32 | 131,136 | 0.410 | 0.189 | 2.17× | 5,906,944 B | 529,408 B | 5,377,536 B |
| stress-kl-fp32 | 523,904 | 0.403 | 0.189 | 2.13× | 23,593,984 B | 2,100,224 B | 21,493,760 B |
| ragged-no-kl-fp32 | 4,112 | 0.336 | 0.187 | 1.79× | 159,232 B | 21,504 B | 137,728 B |
| very-long-kl-fp32 | 131,056 | 0.391 | 0.192 | 2.04× | 5,900,800 B | 528,896 B | 5,371,904 B |

为什么不同 element 数下 Triton 时间都约 0.19–0.23 ms？当前 GPU 很强，而这些 shape 的
kernel 仍处于 launch/reduction overhead 占主导的区间。不能从表格推断任意更大矩阵也恒定
为 0.2 ms。真正应观察的是在受测范围内，Triton 不构造多个完整 `[B,T]` 中间张量，因此显存
增长随 element 数明显慢于 baseline。

部署门只使用至少 32,000 elements 的四个大 shape：

```text
median speedup > 1
median allocated-memory savings > 0
```

正式值分别为 `2.1345×` 和 `5,374,720 bytes`，两项均通过。所有 8 个 case 自身也都加速并
节省 allocated memory，但这不是额外放宽门槛后得到的结论。

## 真实 Qwen 训练对齐

两份配置除名称、输出路径和 `grpo_loss_backend` 外保持一致：

| 项目 | 值 |
| --- | --- |
| 模型 | Qwen2.5-0.5B-Instruct，本地固定 snapshot |
| base dtype | BF16 |
| LoRA | q_proj/v_proj，rank 8，alpha 16，FP32 参数 |
| rollout | Transformers，同一训练模型 |
| prompt | 2 |
| generation/prompt | 4 |
| max completion | 24 tokens |
| seed | 20260716 |
| beta | 0.01 |
| optimizer | fused AdamW，1 step |
| learning rate | 0.002 |

每个 backend 启动全新的 CLI 进程，重新加载模型并以同一 seed 初始化 LoRA。不能在同一进程
先跑 PyTorch 再复用已经更新的模型跑 Triton。

训练 runner 比较三层证据：

1. rollout 语义：prompt、completion、token ids、reward、reward components；
2. step 语义：loss、reward mean、实际记录的 backend；
3. optimizer 后状态：96 个 adapter tensor 的逐 tensor 误差和整体 hash。

两份 replay 的字节 hash 不同，这是预期且被显式保留：`latency_s` 是两条独立进程的真实
墙钟，不可能逐字节相同。排除 latency 后的 rollout/reward 语义完全一致。报告没有删除或伪造
原始 latency 来追求相同文件 hash。

训练结果：

```text
PyTorch loss = -5.960464477539063e-08
Triton loss  = -8.940696716308594e-08
abs error    =  2.9802322387695312e-08

reward mean, both = 1.4369139671325684
adapter exact hash match = true
adapter max abs error    = 0
adapter L2 relative      = 0
```

两条训练的 peak allocated 都为 `2,232,755,712 bytes`。模型前后向、optimizer state 和 live
logits 主导了整步峰值，loss kernel 省下的几十 KB/MB 不一定改变整进程峰值。这与微基准内核
显存下降并不矛盾。

## 首次调用与 JIT 成本

第一个 3×7 case 的 Triton first-call wall time 为约 `0.274 s`，PyTorch 为约 `0.110 s`；后续
Triton shape 的 first-call 多为毫秒级。正式训练的 Triton update 为 `0.389 s`，PyTorch 为
`0.127 s`。这些值说明：

- Triton source 首次需要编译并加载 kernel；
- 单步或极短任务可能永远收不回编译成本；
- 生产进程应在接收流量/训练前 warmup 实际 shape；
- kernel cache 命中仍应按进程、版本和编译环境验证；
- 不能拿 warm benchmark 隐藏 cold-start，也不能拿 cold first step 否定 steady-state kernel。

G12 同时保存两种口径，性能门只使用预先声明的 warm steady-state 口径。

## 两次失败实验及修复

### 失败一：8 个 case 跑完后 provenance 写 artifact 失败

第一次正式微基准已在内存中完成 8 个 case，但默认 config path 是相对路径，provenance 直接
调用 `path.relative_to(ROOT)`，因绝对/相对路径不兼容而抛出 `ValueError`。runner 在写 raw 和
aggregate 前失败，所以这些内存结果被丢弃，不能作为正式证据。

修复增加 `_source_record()`：相对路径先从仓库根目录 resolve，再计算相对展示路径和 SHA-256；
回归测试从无关 cwd 调用该函数。失败摘要保存在：

- `artifacts/g12_relative_config_provenance_failure.json`。

随后从干净修复 commit 重新运行全部 8 个 case，生成当前正式矩阵。

### 失败二：真实训练在 pre-training probe 的 LoRA dtype 失败

第一次真实训练在 PyTorch baseline 的 `model.generate()` 阶段失败：

```text
expected mat1 and mat2 to have the same dtype,
but got: c10::BFloat16 != float
```

base Qwen 是 BF16，LoRA 参数为保证 optimizer 稳定而保留 FP32。训练 log-prob forward 在
autocast 中运行，但 generation probe 不保证 autocast，旧 `LoRALinear.forward()` 直接将 BF16
activation 送给 FP32 adapter linear。

修复为：

```text
adapter input  -> cast FP32
LoRA A/B       -> FP32 low-rank update
adapter update -> cast 到 base_output dtype
base + update
```

这样存储的可训练参数继续是 FP32，inference 输出保持 BF16，梯度仍以 FP32 累积。修复先通过
CPU BF16 regression test 和真实 Qwen generate probe，再从干净 commit 重新运行两条训练。

失败证据保存在：

- `artifacts/g12_training_attempt1_lora_dtype_failure.json`；
- `benchmarks/raw/g12/training_attempt1_lora_dtype_failure/logs/pytorch.log`；
- `artifacts/g12/training_attempt1_lora_dtype_failure/pytorch-policy.json`。

失败时没有 optimizer step，Triton variant 未启动，也没有 aggregate artifact；它不计为训练
对齐结果。

## 支持域与不能外推的结论

正式支持域：

- CUDA tensor；
- current/old/reference log-prob 为 FP32；
- shape `[batch, tokens]`；
- advantage shape `[batch]`；
- mask 与 log-prob 同 shape；
- old/reference/advantage 是固定输入；
- current log-prob 可通过非 contiguous view 连接上游 autograd；
- beta 为 0 或非负，clip epsilon 在 `[0,1)`。

本轮没有证明：

- CPU 可执行 Triton kernel；
- BF16/FP16 log-prob 与 PyTorch BF16 运算逐位等价；
- old/reference/advantage 的梯度；
- 二阶梯度或 `torch.func` 组合；
- 任意 Triton/PyTorch/CUDA/GPU 版本都获得相同速度；
- 首次调用加速；
- 端到端 rollout、model forward、weight sync 或 RL step 加速；
- 多 GPU kernel 并行或跨卡通信收益；
- 非当前 GRPO 公式、其他 KL estimator 或 token aggregation 语义。

如果未来 trainer 改成直接对 BF16 log-prob 求 loss，必须新增 BF16 数值基准和明确 tolerance，
不能静默绕过当前 dtype guard。

## Artifact 与追溯关系

正式微基准：

- `artifacts/g12_triton_grpo_loss_matrix.json`；
- `benchmarks/processed/g12_triton_grpo_loss_matrix.json`；
- `benchmarks/raw/g12/triton_loss_timings.jsonl`，80 行。

正式真实训练：

- `artifacts/g12_triton_training_parity.json`；
- `benchmarks/processed/g12_triton_training_parity.json`；
- `artifacts/g12/training/{pytorch,triton}/`；
- `benchmarks/raw/g12/training/{pytorch,triton}-rollouts.jsonl`；
- `benchmarks/raw/g12/training/logs/{pytorch,triton}.log`。

checkpoint 二进制位于 `outputs/g12/`，遵循仓库既有 `.gitignore` 不提交；正式 aggregate 保存
其运行时 SHA-256，并把 96 个 adapter tensor 的比较结果固化在可提交 JSON 中。复现实验会在
本地重新生成 checkpoint。

`tests/correctness/test_g12_artifact.py` 验证：

- 8 case × 2 backend × 5 repeat = 80 行 raw timing；
- 所有数值、速度、显存和部署门；
- artifact 与 processed 副本逐字节相同；
- 两条训练的 log/replay/result 路径和 hash；
- 8 条 replay 的语义对齐；
- 96 个 adapter tensor 完全一致；
- 两个失败 artifact 的 `formal_result=false` 和原始文件 hash。

## 复现命令

从仓库根目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

CUDA 单元测试：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_triton_grpo.py \
  tests/unit/test_lora.py \
  tests/unit/test_g12_runner.py
```

正式 runner 默认拒绝覆盖现有结果。若要复现实验，请在新 worktree、复制目录或用显式的新
output path 运行；不要删除本仓库的权威 artifact 后伪装成同一次实验。

微基准新路径示例：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_triton_loss_matrix.py \
  --raw-output benchmarks/raw/g12/reproduction/triton_loss_timings.jsonl \
  --output artifacts/g12_reproduction_loss_matrix.json \
  --processed-output benchmarks/processed/g12_reproduction_loss_matrix.json
```

真实训练 runner 的两份 config 固定正式输出路径，所以完整复现应使用新的干净 worktree：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python \
  scripts/run_g12_training_parity.py
```

只验收已提交证据：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python -m pytest -q \
  tests/correctness/test_g12_artifact.py
```

读取核心结果：

```bash
jq '{pass, deployment_gate_pass, expected_cases, actual_cases}' \
  artifacts/g12_triton_grpo_loss_matrix.json

jq '{pass, comparison: {
  loss: .comparison.loss,
  semantic_replay: .comparison.rollout_replay_semantic_match,
  adapter: {
    exact: .comparison.adapter.exact_hash_match,
    max_abs: .comparison.adapter.max_abs_error,
    l2_relative: .comparison.adapter.l2_relative_error
  }
}}' artifacts/g12_triton_training_parity.json
```

## 最终判定

G12 / E12 的实现、单元测试、正式 CUDA 数值/性能/显存矩阵、真实训练集成、raw evidence、失败
审计、报告与零基础教程均已具备。按 `RL_VLLM_COMPLIANCE.md` 的条目门槛，G12 可标记为
`已完成`。

该完成状态只关闭 G12，不代表 `RL_VLLM.md` 全文完成；G13 后续已独立完成，其余待办仍需
分别实现和验收。
