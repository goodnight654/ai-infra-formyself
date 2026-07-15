# Day 52：Triton RMSNorm Kernel 实验报告

## 实验结论

自定义 Triton RMSNorm 已通过 fp32/fp16/bf16、非 2 次幂 hidden size 的数值测试，并完成 27 组 shape/dtype 实测。相对显式 PyTorch reference：

| 指标 | 实测结果 |
|---|---:|
| Triton 配置数 | 27 |
| 加速比最小值 | 2.06× |
| 加速比中位数 | 5.37× |
| 加速比最大值 | 10.71× |
| 最大 fp32 绝对误差 | 1.91e-6 |
| 观察到的最大低精度绝对误差 | 1.56e-2 |

这里的 baseline 是 `rmsnorm_torch` 中可读、逐步执行的 PyTorch 数学实现，不应把该加速比外推为对所有 fused vendor RMSNorm 的优势。

## 环境与方法

- GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- PyTorch：2.11.0+cu130（训练/内核主环境）
- Triton：3.6.0
- warmup：50 次
- repeat：150 次
- shape：rows = 128/1024/4096；hidden = 1024/4096/8192
- dtype：fp16/bf16/fp32

每个配置先用 `torch.testing.assert_close` 验证，再用 `triton.testing.do_bench` 计时。输出位于 `benchmarks/triton_rmsnorm_vs_torch.csv`，Chrome trace 位于 `benchmarks/profiler/rmsnorm_trace.json`。

## 代表性结果

| rows | hidden | dtype | Triton latency | effective GB/s | speedup |
|---:|---:|---|---:|---:|---:|
| 4096 | 4096 | fp32 | 0.0899 ms | 2238.8 | 2.06× |
| 1024 | 4096 | bf16 | 0.0125 ms | 2019.7 | 6.33× |
| 128 | 4096 | fp16 | 0.0061 ms | 514.3 | 6.65× |
| 4096 | 8192 | fp16 | 0.0921 ms | 2186.0 | 10.59× |
| 4096 | 8192 | bf16 | 0.0906 ms | 2222.2 | 10.71× |

`effective GB/s` 是算法流量模型，不等同于物理 HBM 计数器；cache 与权重复用可能使它高于标称 HBM 带宽。精确带宽利用率应进一步用 Nsight Compute 的 DRAM byte counters 校验。

## 瓶颈分析

RMSNorm 的单元素运算量低，主要成本是输入/权重读取、输出写回和行内 reduction，因此大 shape 属于 memory-bound。融合版本避免 PyTorch reference 的中间张量和多次 launch；小 shape 的收益更多来自减少 launch overhead，大 shape 的收益同时来自减少全局显存往返。

fp32 speedup 较低（2.06×–若干倍）是合理结果：字节流量翻倍，单 kernel 的 reduction/带宽成本更明显，而低精度 PyTorch reference 中显式 fp32 cast 和中间操作开销更大。

## 已知限制

- 单行单 program，hidden size 上限暂设 65536；超大 hidden 应使用分层 reduction。
- 未做 autotune，不保证所有 GPU/shape 的最佳 `num_warps`。
- effective bytes 将 weight 按每行读取计入；硬件 cache 会影响实际流量。
- profiler trace 已生成，但 Nsight Systems/Compute 的硬件计数器采集留作换机或图形工具环境中的扩展验证。

## 面试表达

“我先实现显式 PyTorch reference 保证数学语义，再用 Triton 把平方归约、归一化和仿射变换融合成单 kernel。27 组实测中位加速 5.37×，同时用 fp32 累加控制低精度误差。结果说明 launch 与中间显存流量是主要优化空间，但我明确区分了算法 effective GB/s 和硬件 DRAM counter，也没有把显式 baseline 的收益冒充对 vendor fused kernel 的收益。”
