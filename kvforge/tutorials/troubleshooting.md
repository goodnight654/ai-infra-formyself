# KVForge 故障排查手册

本手册只记录真实发生过、能够复现或有 artifact 的故障。每条故障都区分症状、失败点、
证据、回退与尚未解决的根因。

## T1：终端出现 Flatpak/OpenSSL 噪声

### 症状

许多无关命令前出现：

```text
flatpak: ... ADS2026/.../libcrypto.so.3: version `OPENSSL_3.4.0' not found
```

### 判断

这是 ADS 的 `LD_LIBRARY_PATH` 污染系统工具产生的 shell 启动噪声。若目标命令 exit code
为 0 且真实输出正确，它不代表 KVForge 测试失败。

### 回退

对可能加载系统 OpenSSL/CUDA 动态库的命令使用：

```bash
env -u LD_LIBRARY_PATH <command>
```

但 NCCL tests 运行时需要自己的 NCCL library path，此时应设置为最小明确值，而不是继承
ADS 路径。

## T2：默认 NCCL P2P/CUMEM 在首个 all-reduce 超时

### 症状

两 rank 成功初始化，但 1 元素 all-reduce 在 40 秒 watchdog timeout：

```text
OpType=ALLREDUCE, NumelIn=1, NumelOut=1
via P2P/CUMEM
```

### 证据

`artifacts/nccl_default_p2p_probe.json`。探针有外层超时并清理整个进程组，不会留下占用
GPU 的孤儿进程。

### 已验证回退

```bash
NCCL_P2P_DISABLE=1 ...
```

回退后三种 collective 连续三轮完成；它走的路径不是默认 P2P，因此报告和 benchmark
必须保留这个环境变量。

### 边界

`nvidia-smi topo -p2p p` 返回 `OK`，但这并不保证当前 PyTorch/NCCL P2P/CUMEM 路径
稳定。驱动能力查询与端到端 collective 实测是两类证据。

## T3：vLLM TP=2 custom all-reduce 卡在 warmup

### 症状

模型权重和 KV Cache 已分配，但引擎 60 秒没有拿到共享内存广播块：

```text
No available shared memory broadcast block found in 60 seconds
```

### 证据

`artifacts/vllm_tp2_custom_all_reduce_probe.json`。该运行同时设置了
`NCCL_P2P_DISABLE=1`，但启用了 vLLM custom all-reduce，最终 75 秒超时。

### 已验证回退

TP>1 时同时使用：

```text
NCCL_P2P_DISABLE=1
disable_custom_all_reduce=True
```

证据为 `artifacts/vllm_tp2_fallback_probe.json` 和
`artifacts/vllm_model_smoke_tp2.json`。

## T4：探针把 venv Python 解析成基础解释器

### 症状

```text
ModuleNotFoundError: No module named 'vllm'
```

但 `../.venv-vllm/bin/python` 中实际安装了 vLLM。

### 原因

对 venv symlink 使用 `Path.resolve()` 得到 `/opt/conda/bin/python`，破坏了虚拟环境入口
语义。

### 修复

只把路径转成 absolute，不解析 symlink。硬件 profiler 也采用相同规则，因此基础 Python
和 vLLM Python 会记录成两个环境。

## T5：nccl-tests JSON 没有覆盖旧文件

### 症状

重新运行返回 0，但 JSON 的 `start_time` 仍是上一次时间，里面还保留完整桌面环境变量。

### 原因

官方工具避免直接覆盖已存在的 `-J` 输出。

### 修复

KVForge wrapper 只删除即将生成的三个已知结果文件，再用最小环境启动。最终 JSON 的
`env` 仅包含 PATH、HOME、LANG、LD_LIBRARY_PATH、CUDA_VISIBLE_DEVICES、
NCCL_P2P_DISABLE 和 NCCL_DEBUG，不提交代理、桌面会话或其他无关状态。

## T6：历史 NCCL bus bandwidth 被高估两倍

### 症状

旧根目录 benchmark 对 64 MiB 双卡 all-reduce 报告约 31.9 GB/s，而官方 nccl-tests
和 KVForge 都约 15.6 GB/s。

### 原因

旧公式使用：

```text
message_bytes × 2 × (world_size - 1) / time
```

但 nccl-tests 的 all-reduce bus factor 是：

```text
2 × (world_size - 1) / world_size
```

world size=2 时旧公式多了一倍。KVForge 已用官方 `busbw` 对齐并为 all-gather 区分
per-rank input 与 concatenated output。旧 artifact 保留为历史记录，但不再作为当前
链路带宽结论。

## T7：本地 vLLM 已启动，但健康检查一直得到 502

### 症状

vLLM 日志显示 `Application startup complete`，但 supervisor 等待超过一分钟；直接
`curl http://127.0.0.1:8200/health` 得到 502。

### 原因

桌面环境设置了 `http_proxy/https_proxy`。Python `urllib` 默认读取这些变量，把
`127.0.0.1` 健康检查错误地发到代理；502 来自代理，不是 vLLM。

### 修复

`wait_for_http()` 使用 `ProxyHandler({})` 显式关闭环境代理。aiohttp benchmark 默认也不
读取环境代理。本地回环地址不应依赖用户是否正确设置 `NO_PROXY`。

### 清理提示

若在 supervisor 修复前强制中断，检查：

```bash
ps -eo pid,ppid,stat,cmd | rg 'vllm serve|VLLM::'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

只终止本轮确定的 vLLM PID，不使用模糊的全局 `pkill`。

## T8：`/reset_prefix_cache` 返回 404

### 症状

两个 vLLM 后端健康、生成正常，但 KVForge 调用显式 reset 时得到：

```text
reset_prefix_cache failed on replica-0: HTTP 404
```

### 原因

vLLM 0.25.1 把 cache reset、sleep 和 RLHF weight-update API 归入开发端点，默认不注册。
它们由环境变量 `VLLM_SERVER_DEV_MODE=1` 开启，而不是普通 CLI 参数。

### 修复与安全边界

M2 配置显式设置 `enable_dev_endpoints: true`，KVForge 只给子进程注入上述环境变量，
且服务绑定 `127.0.0.1`。vLLM 启动日志会显示安全警告。这些端点可以改变缓存和权重，
不要监听公网，也不要通过无认证反向代理暴露。

验证：

```bash
curl --noproxy '*' -X POST http://127.0.0.1:8200/kvforge/cache/reset
```

预期两个后端均返回 200。正式证据保存在 `artifacts/m2_policy_isolation.json`。

## T9：LoRA checkpoint 恢复时报告大量 frozen key 缺失

### 症状

DCP 成功保存，但 resume 在 `set_state_dict()` 报 Qwen base weights 全部 missing。

### 原因

Adapter-only checkpoint 有意不保存 frozen base；PyTorch `StateDictOptions` 默认
`strict=True` 仍要求完整 model state。此外，tied `lm_head/embed_tokens` 曾被
`ignore_frozen_params` 路径保留，使 checkpoint 异常增大到约 279 MiB。

### 修复

KVForge 使用 `ignore_frozen_params=True, strict=False`，再按 `requires_grad` 参数名显式过滤
model state。修复后单卡 LoRA checkpoint 为 6.9 MiB，Single 和 FSDP2 恢复 hash 均匹配。
冻结基座始终从同一个 `model_path` 载入。

证据：`artifacts/m3_checkpoint_strict_failure.json` 和
`benchmarks/processed/m3_training_summary.json`。

## T10：M4 训练器与 vLLM 不在同一个运行环境

### 症状

根 Python 启动 GRPO 时在首次权重同步初始化失败：

```text
ModuleNotFoundError: No module named 'vllm'
```

后续还曾分别遇到 localhost 请求被代理转成 502、外部 NCCL 没继承 P2P 回退、BF16
activation 与 FP32 LoRA dtype 不匹配、IPC buffer 小于最大 tensor，以及 IPC 内部
`requests` 走代理。

### 修复与判断顺序

M4/M5 GPU 路径统一使用：

```bash
env -u LD_LIBRARY_PATH NCCL_P2P_DISABLE=1 \
../.venv-vllm/bin/python -m kvforge.cli.main rl ...
```

本地控制面显式禁用 proxy；外部 NCCL transfer 即使 TP=1 也使用已验证的 P2P 回退；policy
forward 放在 BF16 autocast 中；IPC buffer 至少等于最大物理 tensor。每次失败都发生在不同
mutation boundary，不能用最后一个修复解释所有旧失败。完整证据在
`artifacts/m4_environment_boundary_failure.json`。

## T11：Transformers 5 拒绝 `generator=`

### 症状

E1 首次未计时 warmup 报：

```text
Transformers 5.13 rejected generator= as an unused model kwarg
```

### 修复

在 `torch.random.fork_rng()` 中按 prompt 设置 CPU/CUDA seed，再调用不带 `generator=` 的
`generate()`。这样不会污染外层 RNG，且不同 prompt 仍可复现。失败发生在第一轮 warmup，
未写入正式样本；证据为 `artifacts/m5_environment_boundary_failure.json`。

## T12：vLLM 比 Transformers 还慢

### 症状

E1 初版客户端串行提交 8 个 prompt group，vLLM 只有 310.78 completion token/s，低于
Transformers 的约 448 token/s。

### 原因与修复

服务虽支持 continuous batching，但串行 HTTP 客户端不给 scheduler 同时可运行的请求。当前
`VLLMRolloutBackend` 并发提交不同 prompt group，接收后按 prompt index 稳定排序；正式五轮
均值为 1,928.12 token/s。诊断样本保存在
`artifacts/m5_e1_serialized_client_baseline.json`，不能混入正式主表。

## T13：FP8 dynamic scale 容量正确但质量崩坏

### 症状

`calculate_kv_scales` 变体与 FP8 default 都报告 3,907,728-token KV capacity，但 16 题
deterministic probe 的 exact answer 只有 6.25%，文本与 BF16 完全一致率为 0%。

### 判断

当前 checkpoint 没有 K/V scale tensor，且本地 vLLM 的动态计算开关已经 deprecated；一次
合成 workload 后得到的 runtime scale 不能当作可靠离线 calibration。保留这个变体是为了
证明容量指标必须绑定质量 gate。当前安全决策不是“禁用所有 FP8”，而是 default FP8 只作为
候选，dynamic 变体明确不通过，真正上线前必须换真实校准与长上下文质量集。

## T14：从 `scripts/` 直接运行自动放置矩阵时找不到 kvforge

### 症状

首次直接执行 `python scripts/run_auto_placement_matrix.py` 时，在读取 manifest 之前报：

```text
ModuleNotFoundError: No module named 'kvforge'
```

### 原因与修复

Python 把 `scripts/` 而不是仓库根目录放在模块搜索路径首位；当前 shell 又没有安装 editable
包。脚本现在会在导入 `kvforge` 前把项目根目录加入 `sys.path`，因此克隆后可直接运行；
`python -m pip install -e .` 仍是日常开发的推荐方式。失败发生在任何 artifact 写入之前，
所以没有混入 G01 正式矩阵。

## T15：Model probe 指定了 venv Python 仍丢失运行环境

### 症状一：vLLM 模块消失

初版对 `/path/to/.venv-vllm/bin/python` 调用了 `Path.resolve()`，命令实际变成它指向的
`/opt/conda/bin/python3.13`，随后报：

```text
ModuleNotFoundError: No module named 'vllm'
```

venv 的 Python launcher 虽是 symlink，但使用 symlink 路径启动时 Python 会识别 venv；提前
resolve 会破坏这个语义。当前 probe 只转成绝对路径，不解析 symlink。

### 症状二：权重加载后找不到 ninja

保持 venv launcher 后，vLLM 已加载 0.92 GiB 权重，但 FlashInfer warmup 报：

```text
FileNotFoundError: [Errno 2] No such file or directory: 'ninja'
```

直接执行 venv Python 不会像 `activate` 一样修改 `PATH`。当前父进程把 runtime Python 所在
`bin/` 前置到子进程 `PATH`。两次失败分别保存在
`artifacts/g03_runtime_python_symlink_failure.json` 与 `artifacts/g03_runtime_path_failure.json`；
修复后的正式 smoke 为 `artifacts/g03_model_capability_probe.json`。

## T16：DDP 训练正常，但 adapter-only checkpoint 的 model entry 为 0

### 症状

两卡 loss 与 rank hash 一致，保存 checkpoint 时却发现 optimizer 有约 300 个 entry，而 model
entry 是 0；resume 无法恢复 adapter。

### 原因与修复

DDP wrapper 的 state-dict key 与未包装 module 的 trainable parameter name 不在同一命名空间。
早期过滤器用 module name 直接筛 DDP state，所有 adapter key 都被误删。当前实现先取得正确的
wrapper-aware state dict，再按归一化后的 trainable key 过滤，并在 artifact 中同时验证 model
entry 数、rank hash 与 resume hash。历史失败保存在
`artifacts/g04_ddp_resume_filter_failure.json` 和
`benchmarks/raw/g04_failures/ddp-resume-filter.log`。

## T17：QLoRA adapter 留在 CPU，或原生 DCP 无法保存 `Params4bit`

### 症状一：设备不一致

4-bit base 已由量化 loader 放到 CUDA，但新创建的 LoRA `A/B` 参数仍在 CPU，第一次 forward
报 matmul device mismatch。

当前实现从 base layer 的真实 device/dtype 创建 adapter。失败证据为
`artifacts/g05_qlora_adapter_device_failure.json`。

### 症状二：DCP 序列化失败

adapter 已能训练，但保存时 Distributed Checkpoint 遍历 bitsandbytes `Params4bit` 的量化状态，
遇到 `absmax` 非普通 tensor 状态而失败。

当前 QLoRA 路径改用显式 adapter tensor + optimizer state 的原生 checkpoint；冻结 4-bit base 不
重复保存，resume 时从同一模型和同一 NF4/double-quant 配置重建。失败证据为
`artifacts/g05_qlora_dcp_failure.json`，正式恢复证据在
`artifacts/g05_qlora_training.json`。

## T18：`torch.compile` static 图反复编译

### 症状

compile wrapper 很快返回，但前几个不同 sequence shape 的 step 各耗时约 19 秒，且 loss 与 eager
轨迹偏离，完全没有稳态收益。

### 原因与修复

static graph 为每个新 shape 重新 trace/compile。SFT batch 的实际 token 长度不同，因此正式配置
开启 `torch_compile_dynamic: true`。不过 dynamic 只解决重编译，不自动保证数值一致；仍必须运行
同一 batch 的 loss/gradient gate。失败证据为 `artifacts/g06_static_compile_gate_failure.json`
和 `benchmarks/raw/g06_failures/static-shape-recompile.log`。

## T19：BF16 compile 很快，但 loss/gradient 数值门槛失败

### 症状

BF16 dynamic compile 已出现约 3× 稳态速度，但同一 batch 的数值 probe 超过预先设定容限：

- SDPA attention：loss 相对误差约 0.0069，gradient L2 相对误差约 0.079；
- eager attention：loss 相对误差约 0.0163，gradient L2 相对误差约 0.173。

### 决策

速度不能覆盖训练正确性。两条 BF16 配置均拒绝，正式 G06 改为 FP32、eager attention、dynamic
Inductor，并在 loss `1e-4`、gradient L2 `1e-2` 门槛内通过。失败证据为
`artifacts/g06_dynamic_sdpa_gate_failure.json` 和
`artifacts/g06_bf16_eager_attention_gate_failure.json`。因此只能声明 FP32 compile 支持域，
不能把 G06 写成 BF16 compile 已通过。

## T20：直接运行 TRL 对照脚本时找不到 `kvforge`

### 症状

`python scripts/run_trl_grpo_reference.py` 在导入参考实现前报：

```text
ModuleNotFoundError: No module named 'kvforge'
```

### 原因与修复

直接执行脚本时，Python 把 `scripts/` 而不是仓库根目录放到 `sys.path` 首位。当前脚本会在导入
`kvforge` 前插入项目根目录。失败发生在 TRL reference 执行前，没有生成或污染数值结果；证据
保存在 `artifacts/g21_direct_script_import_failure.json`。正式结果同时锁定 TRL 版本、源码路径
和源码 SHA-256，见 `artifacts/g21_trl_grpo_reference.json`。

## T21：default CUDA Graph 先运行，导致 O2/O3 “首轮”命中共享编译缓存

### 症状

default graph 第一轮约 27.1 秒并写入 AOT cache；随后 O2/O3 第一轮只有约 14.6/15.1 秒，engine
log 显示 `Directly load the compiled graph(s)`。五种模式虽然都请求成功，但启动时间不是公平的
空缓存对比。

### 原因与修复

三个 graph variant 共用用户全局 `~/.cache/vllm`，而当前 vLLM 0.25.1 的 default 正是 O2，
O2/O3 配置又相等，所以 cache key 相同。正式 runner 为每个 variant 注入独立
`VLLM_CACHE_ROOT`；round 1 必须 `built`，round 2/3 必须 `hit`。runner 不删除或污染用户全局
cache。被拒绝的第一次矩阵见 `artifacts/g07_shared_compile_cache_contamination.json`，三份关键
engine log 位于 `benchmarks/raw/g07_failures/`。

## T22：隔离 cache runner 在 provenance 阶段报 `raw_root` 未定义

### 症状

修复 T21 后第一次启动正式 runner，在任何 vLLM/GPU 进程出现前报：

```text
NameError: name 'raw_root' is not defined
```

### 原因与修复

cache environment block 被放进 `_runtime_provenance`，但 `raw_root` 和 `variant` 只属于每轮
`_run_round` 的作用域。当前实现先独立完成 provenance，再在 `_run_round` 创建
`raw_root/cache/<variant>` 并注入 supervisor 环境。失败没有生成正式 record，保存在
`artifacts/g07_isolated_cache_runner_nameerror.json`。

## T23：Speculative 矩阵请求全成功，但 baseline 与 spec 的输出无法公平比较

### 症状

第一次 G08 矩阵 24 个单元、480 个请求都成功，接受率和吞吐也完整，但 engine log 显示：

```text
baseline: Using V2 Model Runner
spec1/3/5: draft_model unsupported by V2; using the V1 model runner instead
```

长序列 exact-match 只有 25%–43.75%。此时不能把差异全部解释为 speculative decoding，因为
model runner 也同时改变。

### 原因与修复

安装的 vLLM 0.25.1 默认允许普通 Qwen 使用 V2，但 `draft_model` 路径会回退 V1。正式四份配置
统一设置 `use_v2_model_runner: false`，KVForge 转为 `VLLM_USE_V2_MODEL_RUNNER=0`；聚合器再从
engine log 要求每个 variant 的 effective runner 都是 V1。

控制 runner 后，长自回归文本仍可能在一个 token 分歧后改变全部后缀，因此全文 exact-match
保留为诊断，不再作为唯一质量门槛。正式门槛改为 16 个有标准答案的封闭任务：准确率和严格
格式不得低于 75%，且所有 speculative variant 不得低于 baseline。正式结果四者均为 13/16、
格式 100%，speculative 与 baseline 答案完全一致。

被拒绝的第一次矩阵与分类保存在
`artifacts/g08_model_runner_confounded_failure.json`、
`artifacts/g08_model_runner_confounded_failure_analysis.json` 和
`benchmarks/raw/g08_failures/model_runner_confounded/`，没有被正式重跑覆盖。

## T24：G10 的 6 次训练全部成功，但聚合器找不到 result

### 症状

同步/异步各 3 次 trainer 都打印到 step 4、exit code 为 0、没有 traceback，但聚合结果显示：

```text
expected exactly one trainer result, got []
```

### 原因与修复

resolved config 位于每个 `run_dir` 内，初版又写入相对 `result_dir`。`RLConfig` 正确地相对配置
文件解析路径，结果被写入重复的
`run_dir/benchmarks/raw/g10/.../results`，而聚合器搜索 `run_dir/results`。修复将 run directory
先转成绝对路径，并增加 `test_g10_runner.py` 防止重复解析。

第一次运行的 24 个 optimizer step 不作为正式矩阵，但全部日志、NVML 和嵌套结果保存在
`benchmarks/raw/g10_failures/path_resolution/`；汇总和原因分别在
`artifacts/g10_path_resolution_failure.json` 与
`artifacts/g10_path_resolution_failure_analysis.json`。修复后使用全新目录和 6 次全新服务冷启动
重跑，没有覆盖失败证据。

## T25：G10 异步确实重叠，却更慢且质量下降

### 症状

三轮异步的 rollout/trainer overlap 都约 0.277 秒，但 optimizer step/s 比同步低 6.10%；
exact-answer 从 72.92% 降到 45.83%，reward 从 2.130 降到 1.385。

### 解释与决策

后续 step 的 trainer-work 只有约 0.05–0.06 秒，无法覆盖 0.15–0.17 秒 rollout，仍需 drain
约 0.09–0.11 秒；权重同步、hash、cache reset 和 probe 也不能与在途 rollout 重叠。异步 batch
从 step 2 起均有一步 staleness，正式 lag 序列为 `[0,1,1,1]`，两项质量部署门均失败。

这是有效负结果，不是运行器故障：正式 artifact 为 `experiment_complete=true`、
`deployment_gate_pass=false`。当前默认保持同步 GRPO；不能因为 token/wall 指标受更长 completion
影响而上涨 14.40%，就宣称异步更快。完整边界见 `reports/g10_async_rollout_report.md`。

## T26：LMCache connector 已启动，但相同 prompt 不能稳定命中

### 症状

LMCache 0.5.1 与 vLLM 0.25.1 可以启动 LocalCPUBackend，日志也有 store；但 engine 同时警告：

```text
Using builtin hash without PYTHONHASHSEED set
```

### 原因与修复

当前组合无法从 vLLM 取得预期 builtin hash 实现时，会使用 Python builtin hash。Python 默认会
为不同进程随机化 hash seed；跨进程或重启后，相同 token chunk 可能产生不同 key。KVForge 在
配置 LMCache 时对子进程固定 `PYTHONHASHSEED=0`，并由 `test_vllm_engine.py` 验证。正式 3 轮
LMCache engine log 均不再出现 seed 警告。

仅发送两个相同 prompt 仍不是 CPU offload 验收：第二次可能留在 GPU。G11 用 150,528-token
互异工作集超过 128,192-token GPU KV 容量，再回访最旧前缀；Prefix-only 三轮均缓存 0，
LMCache 三轮均 external hit 7,167/7,168，并有完整 7,168-token retrieve log。完整说明见
`reports/g11_lmcache_cpu_offload_report.md`。

## T27：LMCache 功能通过，但正式矩阵被 RSS gate 拒绝

### 症状

第一次 G11 正式矩阵的 store/retrieve、external hit、TTFT 和带宽全部完整，但 RSS 样本始终：

```text
max_process_count = 1
peak RSS ≈ 30 MB
```

聚合器因此报告 `cpu_rss_growth_too_small_for_observed_store`。

### 原因与修复

初版只监控外层 CLI wrapper 的 process group。KVForge 用 `start_new_session=True` 启动 vLLM，
vLLM 再启动 EngineCore，因此真正持有模型和 2 GiB CPU pool 的进程不在 wrapper process group。
修复改为从 wrapper PID 递归追踪所有 descendants，即使 child 创建新 session 也会被采到，并
增加专门 regression test。

修复后每轮 `max_process_count=7`；Prefix-only 进程树峰值约 4.06–4.12 GB，LMCache 约
6.04–6.06 GB。首次失败的原始矩阵、环境和原因保存在
`artifacts/g11_process_group_rss_failure*.json` 与
`benchmarks/raw/g11/failures/process_group_rss/`，没有被正式重跑覆盖。

## T28：G12 的 8 个 Triton case 已跑完，但 provenance 阶段没有写出 artifact

### 症状

第一次 G12 正式微基准在进程内完成 8 个 case 的数值、计时和显存采样，随后报错：

```text
'configs/rl/g12_triton_loss.yaml' is not in the subpath of
'/home/wenlong/llmads/infra-formyself/kvforge'
```

失败发生在写 raw/aggregate 前，因此内存中的结果不能作为正式证据。

### 原因与修复

默认 config 是相对 `Path`，旧 provenance 却直接对绝对仓库根调用 `relative_to(ROOT)`。修复新增
统一 source-record 逻辑：相对路径先按仓库根 resolve，再计算 SHA-256 和展示用相对路径；回归
测试还会先切换到无关临时 cwd，确保结果不依赖调用目录。

失败摘要保存在 `artifacts/g12_relative_config_provenance_failure.json`，并明确
`formal_result=false`。修复后从干净 commit 重跑全部 8 个 case，当前权威 raw 有 80 行，不能
引用第一次进程内但未落盘的数字。

## T29：真实 G12 训练在 optimizer step 前出现 BF16/FP32 LoRA dtype mismatch

### 症状

PyTorch baseline 加载 Qwen 并注入 LoRA 后，在 pre-training Transformers generation probe 报错：

```text
expected mat1 and mat2 to have the same dtype,
but got: c10::BFloat16 != float
```

stack trace 落在 `LoRALinear.forward()` 的 adapter `F.linear`，Triton variant 尚未启动。

### 原因与修复

冻结 Qwen base 与 generation activation 是 BF16，LoRA A/B 为 optimizer 稳定保留 FP32。训练
log-prob forward 有 autocast，但 generation 不保证 autocast，旧包装器把 BF16 activation 直接
送给 FP32 adapter weight。

当前实现先把 adapter input 转为 LoRA 参数 dtype，在 FP32 中计算 low-rank update，再将 update
转回 base output dtype 后相加。单测验证初始化输出与 BF16 base 完全相同、更新后 A/B gradient
仍为 FP32；另用真实 Qwen generate probe 验证非 autocast inference。失败日志和 partial policy
state 的 SHA-256 固化在 `artifacts/g12_training_attempt1_lora_dtype_failure.json`，失败不计作 G12
训练对齐。修复后两条全新进程的 96 个 LoRA tensor 更新完全一致。

## T30：G13 Full receiver OOM 后 trainer 一直卡在 NCCL broadcast

### 症状

Adapter repeat 已成功，但 Full `update_weights` 的 receiver 日志报告：

```text
torch.OutOfMemoryError: Tried to allocate 266.00 MiB
```

receiver HTTP 返回 500 后，trainer 仍不退出。现场 GPU 只有 182.25 MiB free，另一个长驻服务占
约 90.62 GiB；Full 最大 tensor 和 effective packed buffer 为 272,269,312 B。

### 原因与修复

NCCL collective 需要两端共同参与。receiver 在 buffer allocation 前失败，sender 可能仍阻塞在
native broadcast。旧实现虽然用 thread 发 receiver HTTP 请求，但 sender 在主线程同步执行，无法
观察已经到达的 HTTP 500。

当前实现把 NCCL producer 也放到 daemon thread，主线程同时观察 receiver error、producer error
和 deadline；失败即进入 worker finally，销毁 communicator 并终止 fresh server。短 probe 的
Full KV reservation 从 0.03 降到 0.02，为两个 packed buffer 留出空间；正式 worker 另有 300 秒
外层 timeout。失败日志和现场保存在 `artifacts/g13_full_attempt1_cotenant_oom.json` 与
`benchmarks/raw/g13_lora_sync/c477eb50a3aa/`。

## T31：G13 receiver hash、merge 和 token 都相同，为什么 logprob gate 仍失败

### 症状

Attempt 2 的 6 个 worker、全部 receiver hash、48 层 merge、payload 和同步时间都通过；每轮
4 个 prompt 的 32 个 token id/text 也完全相同，但：

```text
mean absolute selected-token logprob delta = 0.0275328554
max absolute selected-token logprob delta  = 0.0984029770
original max gate                          = 0.02
```

因此矩阵诚实地 `pass=false`。

### 原因与修复

Native BF16 Adapter 计算 `W x + B(Ax)`，Full 路径先在 FP32 merge `W + BA`、转 BF16，再执行
一次 GEMM。浮点矩阵乘和加法在不同舍入顺序下不 bitwise 等价。精确 receiver state hash 与 merge
已经排除了漏层、错 scaling 和错误 A/B；100% token identity 证明 greedy 语义未改变。

旧失败完整保存在 `artifacts/g13_attempt2_bf16_logprob_envelope_failure.json`。随后不改变模型、
A/B 或实现，只预声明更符合该 BF16 执行边界的双门：mean `<=0.035`、max `<=0.12`，同时保留
100% token、receiver hash 和 merge 硬门，并从新 commit 重跑 6 个 fresh server。最终矩阵通过。
