# G07 vLLM CUDA Graph 与 O0/O2/O3 验收报告

日期：2026-07-16

正式运行 commit：`54270d46cf40b46fb316cf9a333ee0c0100c0986`

## 结论

G07 已完成。正式矩阵在同一 Qwen2.5-0.5B-Instruct、同一 GPU、同一 workload 下比较：

- `enforce_eager=true`；
- 不指定 optimization level 的 default CUDA Graph；
- 显式 O0；
- 显式 O2；
- 显式 O3。

每种模式进行 3 次独立进程启动。每种模式拥有独立 `VLLM_CACHE_ROOT`：第 1 轮为空缓存首次
使用，第 2/3 轮只命中本模式生成的编译缓存。15 个无预热首请求与 240 个稳态请求全部成功。

Graph/compile 路径把稳态 output throughput 从 eager/O0 的约 1.36–1.38k token/s 提升至
4.30–4.43k token/s，同时把首请求 E2E 从约 371–386 ms 降到约 104–105 ms。代价是空缓存
首次启动从约 17.1 s 增至约 30.1–31.1 s；编译缓存建立后的进程启动约 14.8–15.1 s，仍比
eager/O0 的约 12.8–13.1 s 稍慢。

本机 vLLM 0.25.1 源码显示默认 optimization level 为 O2，且该版本 O2/O3 配置字典相等。因此
default/O2/O3 的小幅性能差异应视作运行方差，不能声称 O3 在这个版本实现了额外优化。

## 运行时语义审计

正式 artifact 记录了实际 vLLM source path 和 SHA-256
`caf6db4d…2806cb05`。本地运行时映射为：

| 级别 | vLLM 0.25.1 CUDA Graph mode | 说明 |
| --- | --- | --- |
| O0 | `NONE` | 无 compile、无 CUDA Graph |
| O1 | `PIECEWISE` | 本轮不是 `RL_VLLM.md` 必测项，只记录源码映射 |
| O2 | `FULL_AND_PIECEWISE` | 当前默认级别 |
| O3 | `FULL_AND_PIECEWISE` | 本版本配置与 O2 相等 |

仅看 YAML 不足以证明运行时生效。每轮 engine log 都解析实际
`enforce_eager`、`CompilationMode` 和 `CUDAGraphMode`：

| Variant | enforce eager | Compilation mode | CUDA Graph mode |
| --- | --- | --- | --- |
| eager | true | `NONE` | `NONE` |
| default | false | `VLLM_COMPILE` | `FULL_AND_PIECEWISE` |
| O0 | false | `NONE` | `NONE` |
| O2 | false | `VLLM_COMPILE` | `FULL_AND_PIECEWISE` |
| O3 | false | `VLLM_COMPILE` | `FULL_AND_PIECEWISE` |

## 方法学

- 模型 dtype：BF16；max model length 512；
- GPU memory utilization：0.12；
- prefix caching：关闭，避免缓存命中混入 compile 对比；
- chunked prefill：开启且所有 variant 相同；
- 首请求：input 128、output 64、concurrency 1、requests 1、warmup 0；
- 稳态：input 128、output 64、concurrency 8、requests 16、warmup 4；
- sampling：temperature 0、ignore EOS，强制生成固定 64 tokens；
- 启动边界：supervisor spawn 至 HTTP health ready；
- 显存边界：从 spawn 前到 shutdown 后的 NVML 时序；
- 每 variant 3 个进程，第一轮空编译缓存、第二/三轮缓存后进程冷启动。

编译缓存二进制只用于本机运行，验证后不提交 Git；engine log 中保留 cache build/hit、实际配置
和每轮 hash。原始请求 JSONL/Parquet、NVML 与完整日志位于 `benchmarks/raw/g07/`。

## 正式结果

| Variant | 空缓存首次启动 s | 缓存后启动均值 s | 首请求 E2E 均值 ms | 首请求 TTFT 均值 ms | 稳态 output tok/s 均值 ± σ | p95 TTFT ms | p95 ITL ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | 17.086 | 13.063 | 386.05 | 58.26 | 1375.46 ± 48.76 | 22.69 | 5.664 |
| default graph | 30.081 | 15.067 | 104.32 | 16.98 | 4426.61 ± 9.73 | 15.16 | 1.622 |
| O0 | 17.066 | 12.813 | 371.39 | 53.09 | 1364.71 ± 66.08 | 20.94 | 5.737 |
| O2 | 31.075 | 15.065 | 104.21 | 16.94 | 4391.92 ± 29.76 | 15.02 | 1.622 |
| O3 | 31.076 | 14.814 | 105.04 | 17.47 | 4300.46 ± 199.65 | 18.13 | 1.678 |

相对 eager：default graph/O2/O3 的稳态 throughput 分别约为 3.22×、3.19×、3.13×。O3 的三轮
方差明显高于 default/O2，其中一轮只有 4018.12 token/s；结合源码配置相等，不能把 O3 的
单轮最好值或平均值解释为独立优化等级收益。

NVML 生命周期 peak allocated/used 的 variant 均值约 13.63–13.68 GB；graph variant 比 eager
高约 8 MiB 的绝对峰值，而 engine log 报 graph capture 自身约 0.11 GiB。由于 NVML 采样包括
进程完整生命周期且 vLLM 会按 memory utilization 分配 KV，不能用 8 MiB 差值代表纯 graph
内存成本；两组数据都保留。

## 编译缓存正确性

正式聚合器要求：

- default/O2/O3：round 1 engine log 必须出现 AOT build，round 2/3 必须直接 load cache；
- eager/O0：全部 round 必须是 `not_used`；
- 每轮必须能从 engine log 解析实际配置；
- 首请求与稳态请求 failed count 必须为 0；
- 5 个 variant × 3 round 共 15 条 record，缺一条不能 `pass`。

正式 artifact 的 `validation_failures=[]`、`matrix_complete=true`、`pass=true`。

## 被拒绝的第一次矩阵

第一次矩阵的 15 个服务进程也都正常完成，但所有 graph variant 共用了用户全局
`~/.cache/vllm`。default round 1 创建 AOT cache 后，O2/O3 round 1 直接命中同一 cache，导致
它们的首次启动时间不再是独立空缓存测量。

这个矩阵未作为正式结果。失败说明保存在
`artifacts/g07_shared_compile_cache_contamination.json`，并保留 default/O2/O3 第一轮原始日志。
隔离 runner 首次修正还出现过一次 provenance helper 变量作用域错误；它发生在 vLLM 启动前，
保存在 `artifacts/g07_isolated_cache_runner_nameerror.json`。

## 复现

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python scripts/run_g07_optimization_matrix.py --rounds 3

jq -e '.pass == true and .matrix_complete == true' \
  artifacts/g07_vllm_optimization_matrix.json
```

如果正式输出已经存在，runner 会拒绝覆盖。完整运行后可用 `--resume` 验证/续跑同一 commit，
或指定新的 `--raw-root`、`--output`、`--processed-output` 做独立实验。不要删除用户的全局 vLLM
cache 来制造“冷启动”；本项目只操作自己的隔离 cache root。

## 验收判断

G07 通过。适用范围为当前 RTX PRO 6000、vLLM 0.25.1、Qwen 0.5B、128→64、并发 1/8。
它证明当前 workload 下 CUDA Graph/compile 有显著稳态收益，并量化了首次/缓存后启动代价；不
代表所有模型、长度或并发都得到 3× 收益。更完整的 workload 外推由 G14–G19 继续验证。
