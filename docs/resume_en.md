# English Resume Draft (AI Infrastructure)

> Replace all angle-bracket fields with verified personal information, then export a one-page PDF. Project metrics are evidence-backed; personal details cannot be inferred.

## <NAME>

<Phone> · <Email> · GitHub: <Repository URL> · <Location>

### Education

**<University>** — <Degree>, <Major>　<Start>–<End>

- Relevant coursework: <include only courses actually taken>

### Skills

- Python, PyTorch, Linux, Git; DDP, FSDP, NCCL, Distributed Checkpoint
- vLLM, SGLang, KV cache, continuous batching, serving benchmarks
- Triton and torch.profiler; Kubernetes scheduling, GPU extended resources, PVC/NetworkPolicy; foundational CUDA and Nsight knowledge

### Projects

**Mini LLM Training Infra Lab**　<Repository URL>

- Built a reproducible Mini-GPT training stack with FP32/FP16/BF16, gradient accumulation, full checkpoint/resume, and profiler instrumentation.
- Implemented NCCL DDP and FSDP FULL_SHARD: achieved 1.80x two-GPU DDP speedup at 90.0% scaling efficiency, and reduced per-rank peak memory for a 25.6M-parameter model from 790.0 MiB to 502.8 MiB, or 289.1 MiB with activation checkpointing.
- Added sharded model/optimizer checkpointing and diagnosed a host-specific NCCL P2P/CUMEM timeout with a reproducible fallback and evidence trail.

**LLM Inference Benchmark Lab**　<Repository URL>

- Built an OpenAI-compatible streaming benchmark that measures TTFT, ITL, TPOT, QPS, p95 latency, and GPU memory across tensor-parallel, concurrency, and 128–4096-token context sweeps.
- Quantified continuous batching on Qwen2.5-0.5B: output throughput scaled from 647 to 17,423 tok/s from concurrency 1 to 32, while TTFT increased from 4.85 to 18.72 ms.
- Benchmarked BF16/FP8, prefix-cache on/off, and SGLang under controlled inputs; observed a 9.1% FP8 throughput gain and 58.0% lower TTFT for repeated 4096-token prefixes, without claiming unmeasured quality preservation.

**Triton RMSNorm Kernel Lab**　<Repository URL>

- Implemented a fused Triton RMSNorm with FP32 reduction, supporting FP16/BF16/FP32 and non-power-of-two hidden sizes; validated correctness across 27 configurations.
- Achieved 5.37x median and 10.71x maximum speedup over an explicit PyTorch math baseline, with latency, effective-bandwidth, and Chrome-trace evidence.

**Kubernetes AI Resource Orchestration Lab**　<Repository URL>

- Built an explainable scheduler simulator across CPU/GPU, shared storage, network capacity, image locality, and priority, with binpack/balanced/spread replay experiments.
- Authored and statically validated 16 Kubernetes objects for quotas, GPU extended resources, RWX storage, NetworkPolicy, image pre-pulling, and scheduler profiles while preserving pending CSI/CNI/GPU-cluster validation boundaries.

### Additional Experience (Optional)

- <Only include verified internships, research, open-source work, or awards; otherwise remove this section.>

### Pre-submission Checklist

- [ ] Replace all placeholders without inventing experience or coursework.
- [ ] Keep the resume to one page and cross-check metrics against repository CSVs.
- [ ] Confirm that repository links are public and README quick starts work.
- [ ] Select only the 4–6 bullets most relevant to each job description.
