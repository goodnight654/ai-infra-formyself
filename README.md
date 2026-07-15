# AI Infra 60d 实验仓库

这个仓库用于按 `plan.md` 记录 AI Infra 训练、推理、GPU profiling 和 benchmark 学习实验。

## 当前状态

阶段 0–7 的训练/推理/kernel 主线、扩展阶段 9 的 Kubernetes 本地调度实验，以及扩展阶段 10 的高级并行/推理调度知识与代码校验已完成；阶段 8 的求职材料已完成。Kubernetes 真实集群、PP/EP/投机解码性能 A/B 与个人外部行动仍保持待办。总览见 [reports/final_60d_summary.md](reports/final_60d_summary.md)。

阶段 0 环境测量已完成：

- 环境报告：[reports/day03_env_report.md](reports/day03_env_report.md)
- GPU inventory：[benchmarks/gpu_inventory.md](benchmarks/gpu_inventory.md)
- NCCL all-reduce baseline：[benchmarks/nccl_baseline.csv](benchmarks/nccl_baseline.csv)
- 复现记录：[implementation.md](implementation.md)

阶段 1 单卡 Mini GPT 训练已完成：

- 训练脚本：[training/mini_gpt_train.py](training/mini_gpt_train.py)
- 训练教程：[docs/mini_gpt_training_tutorial.md](docs/mini_gpt_training_tutorial.md)
- 显存拆解：[docs/training_memory_breakdown.md](docs/training_memory_breakdown.md)
- 正式报告：[reports/day10_single_gpu_training_report.md](reports/day10_single_gpu_training_report.md)
- 精度对比：[benchmarks/single_gpu_amp_vs_fp32.csv](benchmarks/single_gpu_amp_vs_fp32.csv)
- batch sweep：[benchmarks/single_gpu_batch_sweep.csv](benchmarks/single_gpu_batch_sweep.csv)

## 复现命令

```bash
python scripts/collect_env.py --out-dir .
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  scripts/nccl_baseline.py \
  --output benchmarks/nccl_baseline.csv \
  --dtype float32 \
  --numel 262144 1048576 4194304 16777216 \
  --warmup 10 \
  --repeat 50 \
  --dist-timeout-sec 60
python -m unittest tests/test_collect_env.py tests/test_nccl_baseline.py
```

阶段 1：

```bash
python training/mini_gpt_train.py \
  --device cuda:0 --precision bf16 --model-size small \
  --seq-len 128 --batch-size 8 \
  --max-steps 20 --warmup-steps 5

python scripts/run_single_gpu_benchmarks.py \
  --device cuda:0 --model-size small --seq-len 128 \
  --max-steps 110 --warmup-steps 10 --seed 42

PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

注意：阶段 1 使用可学习的合成 next-token 数据，用来验证训练系统和测量基础设施，不用于评价语言模型质量。

阶段 2 DDP / NCCL：

- 代码：[training/ddp_train.py](training/ddp_train.py)
- 教程：[docs/ddp_nccl_notes.md](docs/ddp_nccl_notes.md)
- 报告：[reports/day17_ddp_nccl_report.md](reports/day17_ddp_nccl_report.md)
- 1 GPU vs 2 GPU：[benchmarks/ddp_1gpu_vs_2gpu.csv](benchmarks/ddp_1gpu_vs_2gpu.csv)
- 双卡 batch scaling：[benchmarks/ddp_batch_scaling.csv](benchmarks/ddp_batch_scaling.csv)

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 \
  training/ddp_train.py \
  --model-size small --precision bf16 --seq-len 128 --batch-size 8 \
  --max-steps 110 --warmup-steps 10

python scripts/run_ddp_benchmarks.py \
  --model-size small --precision bf16 --seq-len 128 \
  --max-steps 210 --warmup-steps 10 --seed 42
```

阶段 3 FSDP / ZeRO：

- 代码：[training/fsdp_train.py](training/fsdp_train.py)
- 教程：[docs/fsdp_vs_zero.md](docs/fsdp_vs_zero.md)
- 报告：[reports/day24_fsdp_zero_report.md](reports/day24_fsdp_zero_report.md)
- DDP vs FSDP：[benchmarks/ddp_vs_fsdp_memory.csv](benchmarks/ddp_vs_fsdp_memory.csv)
- Activation checkpointing：[benchmarks/fsdp_activation_checkpointing.csv](benchmarks/fsdp_activation_checkpointing.csv)

```bash
python scripts/run_fsdp_benchmarks.py \
  --model-size medium --precision bf16 \
  --seq-len 256 --batch-size 8 \
  --max-steps 110 --warmup-steps 10 --seed 42
```

阶段 4 Tensor Parallel：

- 代码：[training/toy_tensor_parallel.py](training/toy_tensor_parallel.py)
- 速查与切分图：[docs/dp_tp_pp_cp_cheatsheet.md](docs/dp_tp_pp_cp_cheatsheet.md)
- 报告：[reports/day31_parallelism_report.md](reports/day31_parallelism_report.md)
- TP=1/TP=2：[benchmarks/tp1_vs_tp2_tiny_model.csv](benchmarks/tp1_vs_tp2_tiny_model.csv)

```bash
python scripts/run_tp_benchmarks.py \
  --precision fp32 --seq-len 128 --batch-size 32 \
  --max-steps 210 --warmup-steps 10 --seed 42
```

## 阶段 5：vLLM Serving Lab

- 服务与流式客户端：[inference/vllm_bench](inference/vllm_bench)
- 服务教程：[docs/vllm_serving_tutorial.md](docs/vllm_serving_tutorial.md)
- KV cache 估算：[docs/kv_cache_memory_estimator.md](docs/kv_cache_memory_estimator.md)
- 正式报告：[reports/day38_vllm_inference_report.md](reports/day38_vllm_inference_report.md)

隔离环境安装（本机实际环境为 vLLM 0.25.1+cu129）：

```bash
python -m venv .venv-vllm
# 根据 vLLM 官方 GPU 安装页选择与硬件/驱动匹配的 wheel，再安装 aiohttp socksio。
```

启动服务与单次压测：

```bash
CUDA_VISIBLE_DEVICES=0 TP=1 PORT=8000 \
  inference/vllm_bench/run_server.sh

.venv-vllm/bin/python inference/vllm_bench/run_benchmark.py \
  --base-url http://127.0.0.1:8000 --model infra-qwen \
  --input-len 128 --output-len 128 --concurrency 4 --requests 16 \
  --output benchmarks/manual_vllm.csv
```

完整 TP/concurrency/context 实验：

```bash
.venv-vllm/bin/python scripts/run_vllm_benchmarks.py
```

关键结果：并发 1→32 时输出吞吐 647→17,423 tok/s，mean TTFT 4.85→18.72 ms；0.5B 模型 TP2 比 TP1 慢约 9.7%，但 KV token capacity 约翻倍。

![vLLM concurrency trade-off](reports/figures/vllm_concurrency_tradeoff.png)

## 阶段 6：推理优化与 SGLang 对比

- SGLang 启动：[inference/sglang_bench/run_server.sh](inference/sglang_bench/run_server.sh)
- 指标速查：[docs/inference_metrics_cheatsheet.md](docs/inference_metrics_cheatsheet.md)
- 正式报告：[reports/day45_inference_optimization_report.md](reports/day45_inference_optimization_report.md)
- 原始结果：[benchmarks/vllm_vs_sglang.csv](benchmarks/vllm_vs_sglang.csv)、[benchmarks/quantization_comparison.csv](benchmarks/quantization_comparison.csv)、[benchmarks/prefix_cache_comparison.csv](benchmarks/prefix_cache_comparison.csv)

```bash
# BF16/FP8 与 prefix cache on/off
.venv-vllm/bin/python scripts/run_vllm_optimization_benchmarks.py

# 相同客户端、唯一 prompt、warm-up 后对比 vLLM/SGLang
.venv-vllm/bin/python scripts/run_framework_comparison.py
```

正式框架快照：vLLM 2322 tok/s、mean TTFT 8.59 ms；SGLang 2482 tok/s、mean TTFT 10.15 ms。FP8 当前吞吐约 +9.1%；重复 4096-token prefix 时 caching 将 mean TTFT 降约 58.0%。未做 FP8 质量评测，不声称精度无损。

![Inference optimization](reports/figures/inference_optimization.png)

## 扩展阶段 10：高级并行、异步调度与投机解码

- TP/PP/EP、head 切分、GPTQ/AWQ/FP8 与部署：[docs/advanced_parallel_quantization_serving.md](docs/advanced_parallel_quantization_serving.md)
- vLLM async scheduling：[docs/vllm_async_scheduling.md](docs/vllm_async_scheduling.md)
- 投机解码公式与收益边界：[docs/speculative_decoding.md](docs/speculative_decoding.md)
- 可执行公式校验：[scripts/speculative_decoding_math.py](scripts/speculative_decoding_math.py)

```bash
python scripts/speculative_decoding_math.py \
  --acceptance-rate 0.8 --draft-tokens 4 --draft-cost-ratio 0.05

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q tests/test_speculative_decoding_math.py
```

启动脚本现支持 `TP/PP/DP`、`ENABLE_EXPERT_PARALLEL`、`QUANTIZATION`、`ASYNC_SCHEDULING`、`SPECULATIVE_CONFIG` 和 `API_KEY`。当前只完成配置、推导和 correctness；PP/EP、GPTQ/AWQ、async on/off 与 speculative decoding 尚无真实 A/B 数据。

## 阶段 7：Triton RMSNorm Kernel Lab

- Kernel：[kernels/rmsnorm_triton.py](kernels/rmsnorm_triton.py)
- Benchmark：[kernels/benchmark_rmsnorm.py](kernels/benchmark_rmsnorm.py)
- 学习笔记：[docs/gpu_kernel_basic_notes.md](docs/gpu_kernel_basic_notes.md)
- 正式报告：[reports/day52_triton_kernel_report.md](reports/day52_triton_kernel_report.md)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_rmsnorm_triton.py
python kernels/benchmark_rmsnorm.py \
  --output benchmarks/triton_rmsnorm_vs_torch.csv \
  --trace benchmarks/profiler/rmsnorm_trace.json
```

27 组 shape/dtype 均通过 correctness；相对显式 PyTorch 数学 baseline，中位加速 5.37×、最高 10.71×。该 baseline 不是 vendor fused RMSNorm。

![Triton RMSNorm speedup](reports/figures/triton_rmsnorm_speedup.png)

## 阶段 8：学习与求职材料

- 总结：[reports/final_60d_summary.md](reports/final_60d_summary.md)
- 中英文 bullet：[docs/resume_bullets.md](docs/resume_bullets.md)
- 中英文一页简历草稿：[docs/resume_zh.md](docs/resume_zh.md)、[docs/resume_en.md](docs/resume_en.md)
- 50 题速答：[docs/interview_questions.md](docs/interview_questions.md)
- 1/3/10 分钟讲解：[docs/project_pitch.md](docs/project_pitch.md)
- 20 次投递空白记录：[docs/application_tracker.csv](docs/application_tracker.csv)
- 3 次模拟面试复盘模板：[docs/mock_interview_template.md](docs/mock_interview_template.md)

## 扩展阶段 9：Kubernetes AI 资源编排

- 调度器：[orchestration/resource_scheduler.py](orchestration/resource_scheduler.py)
- Kubernetes manifests：[orchestration/k8s](orchestration/k8s)
- 完整教程：[docs/kubernetes_resource_orchestration_tutorial.md](docs/kubernetes_resource_orchestration_tutorial.md)
- 集群验证与故障演练：[docs/kubernetes_cluster_validation_tutorial.md](docs/kubernetes_cluster_validation_tutorial.md)
- 实验报告：[reports/stage9_kubernetes_orchestration_report.md](reports/stage9_kubernetes_orchestration_report.md)
- 策略结果：[benchmarks/k8s_scheduler_strategies.csv](benchmarks/k8s_scheduler_strategies.csv)

```bash
python orchestration/resource_scheduler.py \
  --scenario orchestration/scenarios/mixed_ai_cluster.json \
  --output benchmarks/k8s_scheduler_decisions.json

python scripts/run_k8s_scheduler_experiments.py

python orchestration/validate_manifests.py \
  --root orchestration/k8s \
  --output benchmarks/k8s_manifest_validation.json
```

混合场景中 3/4 workload 成功调度，超大 GPU 作业保留明确的不可调度原因。策略对照显示：binpack 使用 1 个放置节点并保留 16-core 连续空闲块；spread 使用 2 个节点并将最大 CPU 利用率从 100% 降至 75%，但少一次镜像缓存命中。

![Kubernetes scheduling strategy trade-off](reports/figures/k8s_scheduler_tradeoff.png)

当前主机没有 `kubectl`/kind/minikube 和目标集群，因此只完成模拟器、16 个 YAML 对象的静态策略门禁和真实集群 runbook；没有把 PVC、CNI 或 GPU sharing manifest 冒充已运行证据。

## 全量验证

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python scripts/plot_project_results.py
bash -n inference/vllm_bench/run_server.sh inference/sglang_bench/run_server.sh
python orchestration/validate_manifests.py --root orchestration/k8s
```

## 证据边界

- 当前主机只有 2× RTX PRO 6000，没有 4090。
- 训练数据是系统学习用的可学习合成任务，不是语言模型质量实验。
- 多数 benchmark 是单轮本机快照；做公开性能结论前应增加重复轮次和置信区间。
- 投机解码公式、配置与 correctness 已完成，但真实 target/draft A/B、TensorRT-LLM、完整质量评测和 Nsight 硬件 counter 仍待扩展。
- Kubernetes 真实 API、CSI、CNI 和 GPU Operator 需要目标集群继续验收。
