# Day 31 Tensor Parallel 与并行策略报告

记录日期：2026-07-15  
路线：Toy Tensor Parallel（计划路线 C）  
GPU：2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition  
软件：Python 3.13.13、PyTorch 2.11.0+cu130、CUDA 13.0

## 1. 实现范围

实现一个可反向传播的 TP GPT：

- attention Q/K/V 按 heads 做 column parallel；
- attention output projection 做 row parallel；
- MLP expansion 做 column parallel；
- MLP contraction 做 row parallel；
- 自定义 forward/backward collective；
- TP=1/TP=2 使用同一逻辑权重和同一输入；
- 自动验证 loss、logits checksum 和 rank 一致性。

Embedding、position embedding、LayerNorm 和最终 lm head 保持复制；这是一个教学实现，不声称覆盖 Megatron 的全部 sequence parallel、vocab parallel 和 fused kernel 优化。

## 2. 正式配置

| 项目 | 值 |
| --- | --- |
| 模型 | tiny TP GPT |
| layers / heads / hidden | 2 / 2 / 64 |
| logical parameters | 141,056 |
| precision | fp32（优先数值等价验证） |
| batch / sequence | 32 / 128 |
| steps | 210，前 10 warmup |
| data | 各 TP rank 完全相同 |
| transport | `NCCL_P2P_DISABLE=1` |

## 3. 正确性

| 检查 | 结果 |
| --- | ---: |
| TP1/TP2 initial loss error | 0 |
| TP1/TP2 logits checksum error | 0 |
| TP2 rank checksum spread | 0 |
| TP1 final loss | 2.270459 |
| TP2 final loss | 2.270459 |

权重初始化不是“每 rank 随便初始化一个 shard”，而是先生成相同完整逻辑权重再切片，因此上述比较证明 TP forward/training 与 TP=1 基线等价。

## 4. 性能与显存

| TP | Local params/rank | Adam state/rank | Peak allocated/rank | Step | Tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 141,056 | 1.076 MiB | 93.17 MiB | 1.874 ms | 2,186,181 |
| 2 | 91,456 | 0.698 MiB | 80.57 MiB | 3.121 ms | 1,312,338 |

TP=2：

- local parameter count 下降约 35.2%；
- peak allocated 下降约 13.5%；
- 吞吐为 TP=1 的约 60.0%，即没有加速。

原因是模型极小，每层 attention 和 MLP 都需要 collective；通信与 kernel launch 固定成本超过了矩阵切分带来的计算缩短。TP 的必要性通常来自“单层放不下”或大矩阵能有效并行，而不是小模型自然更快。

## 5. 通信位置

每个 block：

1. Q/K/V column parallel：forward 无通信，backward 对输入梯度 all-reduce。
2. Attention output row parallel：forward 对 partial output all-reduce。
3. MLP up column parallel：forward 无通信，backward 对输入梯度 all-reduce。
4. MLP down row parallel：forward 对 partial output all-reduce。

因此 TP 通常要求同一 TP group 内有 NVLink/NVSwitch 等高带宽互联。当前 P2P 被禁用的 SHM fallback 尤其不利于 TP。

## 6. DP / TP / PP 结论

- DP 切 batch、复制模型，适合提高吞吐。
- TP 切单层权重/heads，需要频繁通信，适合单层太大。
- PP 切 layers，会有 pipeline bubble，需要 micro-batch 调度。
- FSDP 可以与 TP 组合：TP group 内切矩阵，DP/FSDP group 间分片或复制模型。

完整图解见 `docs/dp_tp_pp_cp_cheatsheet.md`。

## 7. 阶段验收

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| 解释 DP/TP/PP | 完成 | cheatsheet |
| 解释 TP 通信 | 完成 | 自定义 autograd collectives |
| tiny 并行训练 | 完成 | TP=1/2 210-step |
| TP=1/2 速度显存 | 完成 | benchmark CSV |
| Transformer TP 切分图 | 完成 | Mermaid 图 |
| 并行训练总结 | 完成 | 本报告 |

## 8. 下一步

进入阶段 5 vLLM 推理。当前环境尚未安装 vLLM；安装前需要选择与 Python 3.13、CUDA 13.0、PyTorch 2.11 兼容的独立推理环境，不能污染训练基准环境。
