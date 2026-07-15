# 单卡训练学习笔记

> 状态：本文件保留阶段 1 的个人知识点笔记。可运行教程见
> `docs/mini_gpt_training_tutorial.md`，真实实验与验收结果见
> `reports/day10_single_gpu_training_report.md`。

# 整体内容

|        时间 | 关卡                    | 目标产出                                  | 验收标准                                            | 常见坑                               |
| --------: | --------------------- | ------------------------------------- | ----------------------------------------------- | --------------------------------- |
| 0:00-0:45 | 训练主循环                 | 写出 `forward → loss → backward → step` | 能解释每一步为什么存在                                     | 忘记 `zero_grad()`；把 loss 当模型输出     |
| 0:45-1:30 | autograd              | 理解计算图和梯度                              | 能说清楚 `.backward()` 后谁有 `.grad`                  | 以为所有 tensor 都会存梯度                 |
| 1:30-2:15 | mini GPT 骨架           | 搭模型、数据、loss                           | 能单卡跑通 20 step                                   | shape 错、label shift 错             |
| 2:15-3:00 | AMP                   | 支持 fp32/fp16/bf16                     | 能解释 autocast 和 loss scaling                     | fp16 溢出/下溢；bf16 不需要同样的 scaling 直觉 |
| 3:00-3:45 | 显存拆解                  | 记录 peak memory                        | 能拆 parameters/grad/optimizer states/activations | 只看模型参数，忽略 activation              |
| 3:45-4:30 | gradient accumulation | 小 batch 模拟大 batch                     | accumulation 后 loss 尺度正确                        | 忘记除以 accumulation steps           |
| 4:30-5:15 | checkpoint/resume     | 保存恢复训练                                | resume 后 step、optimizer、scaler 状态一致             | 只存 model，不存 optimizer/scaler      |
| 5:15-6:00 | profiler + report     | 生成 CSV/报告                             | 能找最耗时 operator 并解释                              | profiler 范围太大或没加 CUDA activity    |


# 知识点记录
1. autograd 
   1. require_grad = Ture
   2. .grad \ .data
   3. 只有leaf tensor 有值 x有值
        x = torch.tensor(2.0, requires_grad=True)
        y = x * 3
        z = y ** 2
        z.backward()
        print(x.grad)
        print(y.grad)
    4. grad_fn tensor 有计算产生的
    5. activationg 是forward过程中产生的中间tensor 包含各种信息
       1. activation 是“被保存用于 backward 的中间 Tensor”
        PyTorch 的 autograd 在 forward 时会为某些操作保存 backward 需要的中间结果；官方文档把这些叫做 saved tensors。这些 tensor 可以被 backward 函数取出来使用，自定义 autograd 里通常通过 save_for_backward() 保存，并在 backward 后由 autograd 引擎释放
        
