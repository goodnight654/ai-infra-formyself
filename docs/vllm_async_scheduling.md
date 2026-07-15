# vLLM 如何进行异步调度

“异步”在本项目中有三层含义，必须分开：

| 层次 | 本仓库/框架中的实现 | 解决的问题 |
| --- | --- | --- |
| 客户端异步 | `asyncio`、`aiohttp`、`Semaphore` 并发发请求 | 避免压测客户端串行阻塞 |
| continuous batching | vLLM 每个 engine step 从 waiting/running requests 重新组 batch | 让新请求动态加入、已完成请求及时离开 |
| engine async scheduling | 调度下一批与上一批 GPU future/采样/输出处理重叠 | 缩小 CPU 调度造成的 GPU 空洞 |

客户端用了 `asyncio` 不等于引擎启用了 async scheduling；引擎开了 async scheduling 也不等于单个请求的因果 token 可以无条件并行生成。

## 1. 每个调度 step 做什么

vLLM V1 scheduler 维护 waiting/running 状态，并受两类预算限制：

```text
max_num_seqs             # 一个 step 最多容纳多少 sequences
max_num_batched_tokens   # 一个 step 最多调度多少 tokens
```

概念流程是：

```text
API 收到请求
  -> waiting queue
  -> scheduler 按 FCFS/priority、token budget、KV blocks 做 admission
  -> 组成本 step 的 prefill/decode batch
  -> worker 执行 model forward + sampling
  -> 更新 token、KV cache、完成/抢占状态
  -> 下一 step 重新组 batch
```

启用 chunked prefill 时，vLLM V1 优先调度 running decode，再用剩余 token budget 放 prefill；过长 prefill 被切块。这能避免长 prompt 长时间阻塞 decode，并把 compute-bound prefill 与 memory-bound decode 混合以提高利用率。

## 2. `--async-scheduling` 具体异步在哪里

同步路径在每个 step 中等待 `execute_model(...).result()`，处理输出后才开始下一次 schedule。当前本机 vLLM 0.25.1 的异步路径使用 batch queue：

```text
CPU schedule batch N
  -> non-blocking execute/sample，future N 入队
CPU 尝试继续 schedule batch N+1
  -> 队列满或没有可调度工作时，才等待最早 future
  -> 按顺序用 output 更新 scheduler/KV/request state
```

`AsyncScheduler` 会先为尚未回到 CPU 的输出 token 记 placeholder，使下一 step 可以推进调度；真实 token 返回后再校正 request 状态和 KV block。对普通非 PP 的 V1 runner，异步调度形成大小为 2 的 concurrent batch queue；当前 V2 runner 与 PP 组合时，队列大小可扩为 `PP size + 1`，同时填 pipeline 并重叠 host 工作。

它主要隐藏的是 CPU scheduling、sampling、IPC/结果处理与 GPU execution 之间的间隙，不会消除：

- 同一请求 token `t+1` 对 token `t` 的因果依赖；
- KV cache 容量上限；
- TP/EP collective 和 PP bubble；
- 过载后的排队延迟。

## 3. 当前仓库的真实状态

本仓库正式 vLLM 0.25.1 server log 已记录：

```text
Asynchronous scheduling is enabled.
```

因此现有 concurrency/context/FP8 benchmark 是在该版本自动启用 async scheduling 的路径上运行的，但仓库尚未做 `on vs off` 单变量 A/B，不能把现有吞吐提升单独归因于 async scheduling。

启动脚本现在可显式控制：

```bash
# 让 vLLM 根据兼容性自动决定（默认）
ASYNC_SCHEDULING=auto inference/vllm_bench/run_server.sh

# 强制开启；不兼容组合应在启动时失败
ASYNC_SCHEDULING=on inference/vllm_bench/run_server.sh

# A/B baseline
ASYNC_SCHEDULING=off inference/vllm_bench/run_server.sh
```

做 A/B 时必须固定模型、revision、GPU、TP/PP/DP、dtype、quantization、prefix cache、chunked prefill、input/output length、请求到达过程和 warm-up。至少比较 TTFT、ITL、output tok/s、p95、CPU utilization 与 GPU timeline；只看 QPS 无法判断长短请求混合下的调度质量。

## 4. 它与 continuous batching、chunked prefill 的关系

- continuous batching 决定“每个 step 选哪些请求”。
- chunked prefill 决定“长 prefill 是否拆开，并怎样与 decode 分享 token budget”。
- async scheduling 决定“host 是否可以在上一个 batch 未完全回收时准备/发出后续 batch”。

三者可以共同工作，但不是同一个开关。实际调优时：

- `max_num_batched_tokens` 较小通常偏向更好的 ITL；
- 较大的 token budget 通常有利于 prefill/TTFT 和吞吐，直到 batch 过大或显存压力上升；
- async scheduling 在 CPU 调度形成明显 GPU gap 时更有价值；GPU 已完全饱和时收益可能很小。

## 5. 兼容性边界

vLLM 当前会在 `auto` 模式遇到不兼容功能时禁用 async scheduling；显式强制开启则倾向于直接报错。0.25.1 中 pooling runner、部分 speculative method/executor、特定 ROCm DeepEP+DBO 组合存在限制。版本迭代很快，部署时应以启动日志和该版本 `vllm serve --help`/官方文档为准，不沿用旧版“PP 永远不兼容”之类的结论。

参考：[vLLM SchedulerConfig](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)、[vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)。
