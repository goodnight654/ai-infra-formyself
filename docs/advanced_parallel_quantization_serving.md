# TP / PP / EP、量化与服务化部署

本文补齐密集模型与 MoE 模型在多卡推理中的并行选型、attention head 切分、GPTQ/AWQ/FP8 量化和 vLLM 服务化配置。命令以本仓库已安装的 vLLM 0.25.1 为接口基线；除已标注的单机 TP/FP8 结果外，PP、EP、GPTQ、AWQ 命令是部署模板，不冒充本机实测。

## 1. TP、PP、EP 分别拆什么

| 策略 | 拆分对象 | 典型通信 | 主要价值 | 主要风险 |
| --- | --- | --- | --- | --- |
| TP | 每层 attention/MLP 的矩阵、Q heads | all-reduce / all-gather | 单层权重放不下；释放单卡 KV 空间 | 每层都通信，强依赖卡间带宽 |
| PP | 连续 Transformer layers | stage 间 activation send/recv | 深模型跨卡/跨节点放置 | pipeline bubble、stage 不均衡 |
| EP | MoE experts 和 routed tokens | all-to-all dispatch/combine | 只放置本 rank 的专家，扩大 MoE 容量 | 热门专家倾斜、all-to-all 长尾 |

在 vLLM 中，总 worker 数通常是：

```text
world_size = DP × PP × TP
```

开启 EP 后，每个 PP stage 内的 expert group 大小是 `EP = DP × TP`。expert layers 使用 EP；attention layers 不会因为开启 EP 自动按 expert 切分：`TP=1` 时 attention 在 DP ranks 间复制，`TP>1` 时 attention 仍在每个 DP group 内按 TP 切。

因此，“EP 拆 attention heads”这个说法不准确：**EP 拆专家，TP 拆 heads**。一个 MoE block 的数据路径是：

```text
attention: TP shard or DP replica
    -> router 选择 top-k experts
    -> all-to-all 把 token 发给 expert 所在 rank
    -> local expert GEMM
    -> all-to-all 把结果送回原 token/rank
```

## 2. 多卡 head 拆分必须检查什么

设 query heads 为 `Hq`，KV heads 为 `Hkv`，tensor parallel size 为 `T`。

第一条硬约束通常是：

```text
Hq % T == 0
local_query_heads = Hq / T
```

MHA 中 `Hq = Hkv`，Q/K/V heads 都可均匀切分。GQA/MQA 中 `Hkv < Hq`，还要处理 KV heads：

```text
if Hkv >= T:
    Hkv % T == 0
    local_kv_heads = Hkv / T
else:
    T % Hkv == 0
    local_kv_heads = 1
    每个逻辑 KV head 在 T / Hkv 个 TP ranks 上复制
```

这与当前 vLLM `QKVParallelLinear` 的实现一致：query heads 总是 partition；KV heads 少于 TP ranks 时进行复制，保证每个 rank 至少有一个 KV head。

例如 `Hq=32, Hkv=8`：

| TP | 每 rank Q heads | 每 rank KV heads | KV 行为 |
| ---: | ---: | ---: | --- |
| 4 | 8 | 2 | 均匀切分 |
| 8 | 4 | 1 | 均匀切分 |
| 16 | 2 | 1 | 每个逻辑 KV head 复制到 2 ranks |
| 6 | 非整数 | 非整数 | 不应选择 |

选 TP 前应读取模型 `config.json` 的 `num_attention_heads`、`num_key_value_heads` 和 hidden size，并实际启动验证模型实现。不要只验证总 GPU 数可整除；某些模型还有 fused-QKV packing、quantization group size 或自定义 attention 的额外约束。

## 3. PP 与 EP 的组合边界

- 单机高速互联优先放 TP；跨节点通常优先让 PP 跨节点，减少逐层 TP collective 穿越慢网络。
- PP stage 应按参数量和实际执行时间平衡，而不是只按 layer 数平均；MoE layer、embedding 和 lm head 的成本可能明显不同。
- EP 的核心瓶颈是 token dispatch，而不是 head divisibility。需要观察每个 expert 的 token 数、all-to-all 时间、丢弃/容量策略和 p95 ITL。
- 热门 expert 会造成部分 ranks 等待。EPLB/冗余 expert 可以缓解倾斜，但会占用额外权重显存，不能只看平均负载。
- Dense 模型没有 experts，开启 `--enable-expert-parallel` 没有合理语义。

## 4. GPTQ、AWQ、FP8 怎么选

| 方法 | 常见形态 | 校准/核心思路 | 容量潜力 | 适合场景 |
| --- | --- | --- | --- | --- |
| GPTQ | INT4 weight-only，常写 W4A16 | 用校准数据和近似二阶信息逐列量化，并补偿已量化权重误差 | 权重约为 BF16 的 1/4，另有 scale/zero-point 元数据 | 显存容量优先、已有兼容 GPTQ checkpoint/kernel |
| AWQ | INT4 weight-only，常写 W4A16 | 用 activation 统计识别显著通道，通过缩放降低关键权重的量化误差 | 与 INT4 GPTQ 同量级 | 需要低比特权重且有匹配 AWQ/Marlin kernel |
| FP8 | 常见 W8A8，也有 weight-only/在线变体 | 浮点指数保留动态范围；E4M3 偏精度，E5M2 偏范围 | 原始权重约为 BF16 的 1/2 | Ada/Hopper/Blackwell 等有优化 FP8 kernel 的平台 |

“4-bit 所以一定 4× 加速”是错误推导。量化后的真实性能取决于：

1. kernel 是否原生消费压缩权重，还是先反量化；
2. workload 是 weight-bandwidth bound、KV-bandwidth bound 还是 compute bound；
3. batch/concurrency 是否足以发挥量化 GEMM；
4. scale、zero-point、packing 和 workspace 开销；
5. 模型质量是否用 perplexity/任务集/生成一致性单独验收。

本仓库只实测过 vLLM 0.25.1 的在线 FP8 路径：日志选择 `Fp8PerTensorOnlineLinearMethod`，当前 0.5B workload 吞吐从 2290.7 增至 2498.2 tok/s（约 `+9.1%`），但没有质量评测。GPTQ/AWQ 尚未实测，不能从 FP8 结果外推。

## 5. vLLM 部署模板

本仓库启动脚本支持以下环境变量：

```text
TP / PP / DP
ENABLE_EXPERT_PARALLEL=0|1
QUANTIZATION=fp8|awq|gptq|...
ASYNC_SCHEDULING=auto|on|off
SPECULATIVE_CONFIG='<JSON>'
HOST / PORT / API_KEY
```

脚本为当前机器保留 `LOCAL_TP_FALLBACK=1` 默认值，会在 `TP>1` 时设置 `NCCL_P2P_DISABLE=1` 并关闭 custom all-reduce。它是本机 P2P 挂起的已验证回退，不是通用最优配置；有正常 NVLink/NVSwitch/IB 的环境应设置 `LOCAL_TP_FALLBACK=0` 后重新 benchmark。

两卡 dense TP：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
TP=2 PP=1 DP=1 \
MODEL=Qwen/Qwen2.5-0.5B-Instruct \
inference/vllm_bench/run_server.sh
```

8 卡 dense，TP×PP：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
TP=4 PP=2 DP=1 LOCAL_TP_FALLBACK=0 \
MODEL=/models/large-dense-model \
inference/vllm_bench/run_server.sh
```

8 卡 MoE，attention 复制、experts 做 EP：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
TP=1 PP=1 DP=8 ENABLE_EXPERT_PARALLEL=1 \
MODEL=/models/moe-model \
inference/vllm_bench/run_server.sh
```

预量化 AWQ/GPTQ checkpoint 通常会从模型 `quantization_config` 自动识别；只有 checkpoint 元数据与运行方式要求时才显式设置 `QUANTIZATION`：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/models/model-awq QUANTIZATION=awq \
inference/vllm_bench/run_server.sh

CUDA_VISIBLE_DEVICES=0 \
MODEL=/models/model-gptq QUANTIZATION=gptq \
inference/vllm_bench/run_server.sh
```

生产部署还需要补齐脚本之外的部分：固定 model revision/image digest、只把 vLLM 暴露给可信网络、设置 API key 或由网关鉴权、TLS termination、readiness/liveness、请求超时与限流、Prometheus 指标、滚动发布和代表性质量回归。`HOST=0.0.0.0` 不是“完成服务化”的充分条件。

## 6. 验收顺序

1. 启动日志确认 TP/PP/DP/EP rank 映射、quantization kernel 和 async scheduling 实际状态。
2. 小请求 correctness smoke test，再测固定 input/output 的 TTFT、ITL、吞吐和 p95。
3. TP/PP/EP 分别做单变量 A/B；MoE 额外记录 expert token histogram 和 all-to-all 时间。
4. 量化方案必须同时跑系统性能与质量集，任何一边缺失都只能写“部分验收”。
5. 压到 SLO 边界，记录 OOM、preemption、超时、错误率和恢复行为。

## 7. 参考资料

- [vLLM Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
- [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
- [vLLM Quantization](https://docs.vllm.ai/en/stable/features/quantization/)
- [GPTQ paper](https://arxiv.org/abs/2210.17323)
- [AWQ paper](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf)
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
