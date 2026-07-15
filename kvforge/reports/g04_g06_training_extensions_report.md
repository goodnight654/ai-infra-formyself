# G04–G06 与 G21 训练扩展验收报告

日期：2026-07-15

实现运行 commit：`57305e0d95e9723b5b3f0e33973e6eb4581a9be7`

TRL 对照运行 commit：`db4a20862c6464615661207b9fe0641b9d52c5f3`

## 结论

本轮完成四项 `RL_VLLM.md` 全文缺口：真实双卡 DDP SFT、真实 NF4 QLoRA、
`torch.compile` SFT 数值/性能门槛，以及 KVForge GRPO loss 对已安装 TRL 实现的直接数值
对照。四项正式 artifact 的 `pass` 均为 `true`。

这个结论有两条重要边界：

1. G04 为了验证 DDP 同步正确性，让两卡处理同一个 batch。因此总计算吞吐约翻倍，唯一数据
   吞吐没有提升；它不是 data-parallel scaling 声明。
2. G06 的 BF16+compile 两种尝试均未通过预先设定的梯度一致性门槛。正式通过项是
   FP32、eager attention、dynamic Inductor。BF16 失败没有被删掉，也不能从 FP32 结果外推为
   BF16 编译可安全训练。

## 实验对象与共同规则

- 模型：本地 Qwen2.5-0.5B-Instruct checkpoint；
- 数据：`data/sft/math_train.jsonl`；
- LoRA：`q_proj`/`v_proj`，rank 8，alpha 16；
- seed：`20260715`；
- optimizer：fused AdamW；
- 正式矩阵入口：`python scripts/run_training_extensions.py`；
- 每种训练均保存逐步 loss、显存、吞吐、checkpoint 与 resume 证据；
- 失败尝试存入 `benchmarks/raw/g04_failures/`、`g05_failures/`、`g06_failures/` 对应的
  独立 artifact/log，不进入通过统计。

## G04：真实双卡 DDP

实现使用 `torch.nn.parallel.DistributedDataParallel`，world size 为 2，关闭 buffer broadcast，
开启 gradient bucket view。LoRA 参数由 DDP 做梯度同步；checkpoint 仍然只保存 adapter 和
optimizer 状态。

| 指标 | Single | DDP 两卡 |
| --- | ---: | ---: |
| 四步 loss | 1.707088 / 1.351999 / 1.335329 / 1.356576 | 完全相同 |
| 最终 trainable hash | `c02549fc…cdef5b2` | 相同 |
| 平均 compute token/s | 666.07 | 1304.86 |
| 平均 unique token/s | 666.07 | 652.43 |
| peak allocated | 1,206,623,232 B | 1,535,355,904 B/rank 0 |
| profiler communication | 0 µs | rank 0: 518.08 µs；rank 1: 2438.79 µs |
| checkpoint | 7,221,023 B | 7,253,910 B |

四步最大 loss 绝对误差为 0，最终参数 hash、rank 间 hash、断点恢复后 hash 均一致。DDP 训练
链路和恢复链路因此通过正确性门槛。

正式证据：`artifacts/g04_ddp_training.json`；逐段运行结果位于 `artifacts/g04/`。

## G05：真实 NF4 QLoRA

QLoRA 路径通过 Transformers `BitsAndBytesConfig` 加载 4-bit frozen base，配置为 NF4、double
quant、BF16 compute。正式模型中检测到 168 个 `Linear4bit` 模块，证明不是只写了配置但仍
加载 BF16 base。LoRA adapter 保持可训练。

| 指标 | BF16 LoRA | NF4 QLoRA |
| --- | ---: | ---: |
| peak allocated | 1,206,623,232 B | 667,975,680 B |
| 减少 | — | 538,647,552 B（44.64%） |
| frozen parameter storage | — | 451,325,696 B |
| 四步 loss | 1.707088 / 1.351999 / 1.335329 / 1.356576 | 1.790118 / 1.387833 / 1.464321 / 1.476104 |
| checkpoint | 7,221,023 B | 6,605,115 B |

QLoRA loss 全部有限，rank hash 与 resume hash 均通过。由于量化基座改变了 forward，QLoRA 与
BF16 LoRA loss 不应被要求逐位相同。

原生 Distributed Checkpoint 无法序列化 bitsandbytes `Params4bit.absmax` 非 tensor 状态，
所以 QLoRA 使用项目内的 adapter+optimizer checkpoint 格式。该回退只保存可训练 adapter，
恢复时仍需同一个冻结基座与量化配置。

正式证据：`artifacts/g05_qlora_training.json`；逐段运行结果位于 `artifacts/g05/`。

## G06：`torch.compile` 数值和性能门槛

正式配置固定 FP32、eager attention、Inductor `default` mode 和 dynamic graph。正确性先在
optimizer update 之前，对同一 batch 比较 eager/compiled loss 及全部 96 个可训练梯度张量；
通过后才报告四步 optimizer trajectory。

| 数值门槛 | 实测 | 容限 | 结果 |
| --- | ---: | ---: | --- |
| loss 相对误差 | 9.04e-7 | 1e-4 | 通过 |
| gradient L2 相对误差 | 1.05e-5 | 1e-2 | 通过 |
| 最大单元素 gradient 绝对误差 | 5.54e-6 | 仅记录 | — |
| 四步 trajectory 最大 loss 绝对差 | 1.91e-6 | 仅记录 | — |

性能数据：compile warmup 为 62.54 s；compile wrapper 构造为 0.458 s；eager/compiled 稳态
step 均值分别为 0.04498/0.01747 s，正式形状上为 2.57×。显存分别为
2,263,290,368/2,277,048,320 B。编译收益必须把 62.54 s warmup 摊销后再判断，不能只引用稳态
倍数。

最终 checkpoint 的逐字节 hash 不同，因此报告明确使用预先定义的 loss/gradient 数值门槛，
不声称逐位确定性。

被拒绝的边界：

- static compile 对不同 sequence shape 重编译，首三步约 19 s，且 loss 偏离；
- BF16+SDPA dynamic compile 的 loss 相对误差约 6.9e-3、gradient L2 相对误差约 7.9e-2；
- BF16+eager attention 的 loss 相对误差约 1.63e-2、gradient L2 相对误差约 1.73e-1。

正式证据：`artifacts/g06_torch_compile_training.json`；逐段结果位于 `artifacts/g06/`；三类
失败 evidence 位于 `artifacts/g06_*_failure.json` 和 `benchmarks/raw/g06_failures/`。

## G21：直接对照 TRL GRPO

参考适配器调用已安装 TRL 1.8.0 的 `GRPOTrainer._compute_loss`，不是复制一份 TRL 公式。
artifact 同时记录源码绝对路径及 SHA-256 `52d9a6c1…d1ba4917`，防止库版本悄然变化。

三组 float64 随机小 batch 覆盖：

- shape 4×5、`beta=0.0`；
- shape 8×7、`beta=0.04`；
- shape 3×11、`beta=0.1`。

每组都包含变长 completion mask。三组 loss 绝对误差和最大梯度绝对误差均为 0，门槛为
`1e-12`。这证明当前受测 loss 语义与该版本 TRL 对齐；它不证明 rollout、reward 或 optimizer
全链路等价。

正式证据：`artifacts/g21_trl_grpo_reference.json`。

## 复现

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
python -m pip install -e '.[qlora,trl-reference]'

NCCL_P2P_DISABLE=1 python scripts/run_training_extensions.py
python scripts/run_trl_grpo_reference.py

jq -e '.pass == true' artifacts/g04_ddp_training.json
jq -e '.pass == true' artifacts/g05_qlora_training.json
jq -e '.pass == true' artifacts/g06_torch_compile_training.json
jq -e '.pass == true' artifacts/g21_trl_grpo_reference.json
```

正式矩阵会占用两张 GPU，并会触发一分钟量级的 Inductor 首次编译。完整教学和逐层诊断见
`tutorials/12_training_extensions.md` 与 `tutorials/13_grpo_trl_reference.md`。

## 验收判断

- G04：通过；DDP、同步、恢复、Profiler 证据完整。
- G05：通过；真实 4-bit 模块、显存下降、训练与恢复证据完整。
- G06：在明确的 FP32 支持域内通过；BF16 compile 仍是已知不支持边界。
- G21：通过；直接 TRL 实现的 loss 与梯度对照误差为 0。
