# 单卡训练显存拆解

## 1. 显存由什么组成

训练峰值显存可近似写成：

```text
parameters
+ gradients
+ optimizer states
+ saved activations
+ temporary workspaces
+ allocator fragmentation/cache
```

对于本阶段 small 模型：

| 项目 | 实测或估算 | 原因 |
| --- | ---: | --- |
| 参数量 | 3,323,392 | embedding/head 权重绑定后去重 |
| fp32 参数 | 12.68 MiB | 参数量 × 4 bytes |
| 梯度完全物化 | 12.68 MiB | 每个 fp32 参数对应一个梯度 |
| AdamW state | 25.36 MiB | `exp_avg` + `exp_avg_sq`，约参数的 2 倍 |
| 参数+梯度+Adam | 50.72 MiB | 尚不包括 activation 和临时 workspace |

`zero_grad(set_to_none=True)` 后，脚本记录的实际 gradient bytes 为 0；这不表示 backward 不需要梯度显存，而是 optimizer step 后引用已被释放。

## 2. 精度实验的真实峰值

固定 small、batch=8、seq=128：

| 精度 | Peak allocated | Peak reserved | 吞吐 tokens/s |
| --- | ---: | ---: | ---: |
| fp32 | 131.18 MiB | 148.00 MiB | 261,257 |
| fp16 | 109.18 MiB | 126.00 MiB | 238,385 |
| bf16 | 109.18 MiB | 126.00 MiB | 247,244 |

这里模型参数仍是 fp32；autocast 主要减少部分 activation、算子输入输出和 workspace。AMP 比 fp32 少约 16.8% peak allocated。

## 3. Batch size 为什么影响显存

固定 bf16、small、seq=128：

| Batch | Peak allocated | Peak reserved | 吞吐 tokens/s |
| ---: | ---: | ---: | ---: |
| 4 | 83.37 MiB | 90.00 MiB | 117,829 |
| 8 | 109.18 MiB | 126.00 MiB | 245,980 |
| 16 | 154.81 MiB | 184.00 MiB | 481,707 |
| 32 | 241.33 MiB | 298.00 MiB | 882,258 |

参数和 optimizer state 不随 batch 变化；主要增加的是 activation 和 attention/MLP 临时 Tensor。吞吐随 batch 提升，是因为更大的矩阵更容易填满 GPU。

## 4. Allocated 与 reserved

- `memory_allocated`：当前活跃 Tensor 真正占用的显存。
- `memory_reserved`：PyTorch caching allocator 向 CUDA 申请并保留的显存。
- reserved 通常高于 allocated；差值不是内存泄漏，可能是空闲 cache 或碎片。

跨配置 benchmark 必须使用独立进程，或者至少清 cache 并重新统计。本项目使用独立进程，减少 allocator 历史状态造成的偏差。

## 5. Adam 为什么昂贵

AdamW 为每个参数保存：

```text
parameter: 4 bytes (fp32)
gradient: 4 bytes
first moment exp_avg: 4 bytes
second moment exp_avg_sq: 4 bytes
```

仅这些常驻状态就约 16 bytes/parameter；混合精度训练若还维护 fp32 master weights，具体实现可能需要更多。FSDP/ZeRO 阶段将研究如何把这些状态分片到多张 GPU。

## 6. 如何降低显存

1. 使用 bf16/fp16 autocast。
2. 降低 micro batch，用 gradient accumulation 保持 effective batch。
3. 降低 sequence length；attention 的部分中间量随序列长度平方增长。
4. activation checkpointing：用额外 forward 计算换保存量。
5. FSDP/ZeRO：跨设备分片参数、梯度或 optimizer state。
