# GPU Kernel 与 Triton 学习笔记

## 1. 从张量程序理解 Triton

CUDA 通常以 thread/block 为核心编程；Triton 让一个 program instance 处理一块张量。核心概念是：

- `tl.program_id(axis)`：当前 program instance 的编号；
- `tl.arange`：块内向量化 offset；
- `mask`：处理不能整除 block 的边界；
- `tl.load/tl.store`：显式访问全局显存；
- `BLOCK_SIZE`、`num_warps`：决定并行粒度与资源占用。

本项目的 RMSNorm 让每个 program 处理一行。hidden size 向上补到 2 的幂，用 mask 避免越界；元素先提升到 fp32 做平方和 reduction，再乘逆 RMS 和 weight，最后写回输入 dtype。

## 2. 为什么 RMSNorm 通常 memory-bound

每个元素只进行少量平方、乘法和加法，却至少要读取输入与权重并写出结果，算术强度较低。规模足够大后，性能主要受以下因素限制：

```text
全局显存带宽
+ reduction 的同步/归约成本
+ 小张量时的 kernel launch 固定开销
```

判别方法不是只看 FLOPS：应比较有效 GB/s 与硬件带宽、观察规模变大后 latency 是否近似随字节数增长，并用 profiler 检查是否存在多个额外 kernel 或 CPU launch gap。

## 3. 融合为何有效

显式 PyTorch reference 依次产生 cast、square、mean、rsqrt、multiply 等操作，可能产生中间张量并启动多个 kernel。Triton 在一个 kernel 内完成读取、归约、归一化、仿射变换和写回：

- 少读写中间张量；
- 少 kernel launch；
- 中间值保存在寄存器/SRAM；
- 可以为具体 shape 选择 block/warps。

融合也不是免费午餐。过大的 block 会增加寄存器压力，降低 occupancy；复杂融合可能导致编译时间上升或复用性下降。

## 4. 公平 benchmark 清单

1. 固定 GPU、软件版本、shape、dtype 和数学定义。
2. 先验证数值正确性，再测速度。
3. warmup 排除首次 JIT、cache 填充和频率爬升。
4. CUDA 是异步的，计时工具必须包含同步语义。
5. 重复足够次数并报告分位数或稳定统计量。
6. 同时测试小/中/大 shape，避免只挑最佳点。
7. 明确 baseline：本项目比较的是可读的“显式 PyTorch RMSNorm”，不是供应商高度融合的专用算子。
8. 报告失败 shape、精度 tolerance 与测量公式。

## 5. 本项目代码阅读顺序

```text
kernels/rmsnorm_triton.py
  ├─ rmsnorm_torch：数学 reference
  ├─ _rmsnorm_kernel：Triton program
  └─ rmsnorm_triton：shape 检查、launch grid、block/warp 选择

kernels/benchmark_rmsnorm.py
  ├─ correctness check
  ├─ warmup/repeat latency
  ├─ effective GB/s 与 speedup
  └─ torch.profiler Chrome trace
```

复现：

```bash
python kernels/benchmark_rmsnorm.py --warmup 50 --rep 150
```

用 `chrome://tracing` 或 Perfetto 打开 `benchmarks/profiler/rmsnorm_trace.json`，查看 kernel timeline 与 launch gap。
