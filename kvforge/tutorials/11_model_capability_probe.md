# 第 11 章：判断模型能否被当前 vLLM 加载

模型目录里有权重文件，不代表当前机器和 vLLM 一定能加载它。本章从零解释模型格式、运行时
后端、GPU 能力与真实加载之间的区别，并带你生成可审计的 Model Registry capability artifact。

## 1. 学习目标

完成本章后，你应能：

1. 从 `config.json` 判断 checkpoint 是否声明 FP8、AWQ 或 GPTQ；
2. 查询当前 vLLM 是否注册相应后端；
3. 检查 GPU compute capability 是否达到后端门槛；
4. 检查模型架构是否在当前 vLLM registry 中；
5. 用真实 checkpoint 完成“加载并生成 1 token”的 smoke；
6. 解释为什么 runtime 支持某格式不等于当前 checkpoint 就是该格式。

## 2. 四层检查模型

把加载模型想成播放一张光盘：

- **checkpoint 层**：光盘本身是什么格式；
- **vLLM 后端层**：播放器是否实现该格式的解码器；
- **GPU 层**：硬件是否满足解码器指令门槛；
- **架构与真实加载层**：播放器是否认识这类模型，而且能完整读权重并执行一次生成。

只有四层都通过，才可以说“这个 checkpoint 可由当前 vLLM 加载”。例如当前 BF16 Qwen 的
运行时支持 AWQ，但文件本身不是 AWQ，因此不能用 `--quantization awq` 强行把 BF16 权重
解释为 AWQ。

## 3. 准备路径

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge

MODEL=/home/wenlong/llmads/infra-formyself/.cache/huggingface/hub/\
models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/\
7ae557604adf67be50417f59c2c2f167def9a775
VLLM_PYTHON=/home/wenlong/llmads/infra-formyself/.venv-vllm/bin/python
```

上面的反斜杠只是把长路径分行。若本机 snapshot hash 不同，用以下命令定位：

```bash
find -L ../.cache/huggingface/hub \
  -path '*/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/config.json'
```

## 4. 先做静态 inspect

```bash
python -m kvforge.cli.main model inspect \
  --model-path "$MODEL" \
  --kv-dtype bf16 \
  --available-kv-memory-gib 60 \
  --output artifacts/my_model_manifest.json
```

查看 checkpoint 声明：

```bash
jq '{architectures, dtype_declared, checkpoint_quantization_method,
  quantization_config}' artifacts/my_model_manifest.json
```

当前模型的 `checkpoint_quantization_method` 是 `null`，表示 config 没有声明权重量化；它不是
探测失败，而是一个原生 BF16 checkpoint。AWQ/GPTQ 模型通常会在 `quantization_config` 中
给出 `quant_method`，不同工具可能写成 `auto_awq`、`awq_marlin`、`auto_gptq` 或
`gptq_marlin`，KVForge 会归一化成 `awq` 或 `gptq`。

## 5. 运行版本与格式 probe

只检查运行时、不加载权重：

```bash
env -u LD_LIBRARY_PATH python -m kvforge.cli.main model probe \
  --model-path "$MODEL" \
  --runtime-python "$VLLM_PYTHON" \
  --output artifacts/my_runtime_probe.json
```

查看格式矩阵：

```bash
jq '.formats | with_entries(.value |= {
  runtime_registered,
  minimum_compute_capability,
  hardware_supported,
  architecture_supported,
  runtime_format_supported,
  checkpoint_declares_format,
  checkpoint_loadable_as_this_format,
  reason
})' artifacts/my_runtime_probe.json
```

关键字段含义：

- `runtime_registered`：这个 vLLM 版本包含后端；
- `hardware_supported`：所有被探测 GPU 都达到最低 compute capability；
- `architecture_supported`：checkpoint 的 architecture 在 vLLM registry 中；
- `checkpoint_declares_format`：文件 config 声明自己就是该格式；
- `checkpoint_loadable_as_this_format`：以上条件同时成立；
- `reason`：为什么得到该结论。

## 6. 做真实 load smoke

```bash
env -u LD_LIBRARY_PATH python -m kvforge.cli.main model probe \
  --model-path "$MODEL" \
  --runtime-python "$VLLM_PYTHON" \
  --run-load-smoke \
  --timeout-sec 300 \
  --max-model-len 128 \
  --gpu-memory-utilization 0.10 \
  --output artifacts/my_model_load_smoke.json
```

这条命令会占用一张 GPU，完成架构解析、权重加载、KV 分配、kernel warmup，并生成 1 token。
`max_model_len=128` 和 10% 显存让 smoke 保持小而真实；它不是性能 benchmark。

检查成功条件：

```bash
jq '{status, vllm_load_status, load_smoke,
  implementation_commit: .provenance.implementation_commit}' \
  artifacts/my_model_load_smoke.json
```

必须同时看到：

```text
status = ok
vllm_load_status = load_and_generate_ok
load_smoke.status = ok
completion_token_count = 1
probe_process.exit_code = 0
```

不要只看生成文字是否“好”。这个 smoke 的问题是加载和执行能力，不是模型回答质量。

## 7. 合并到统一 Model Registry manifest

完整 engine stdout/stderr 可能很长，所以统一 manifest 只保留摘要和 probe artifact 路径：

```bash
python -m kvforge.cli.main model inspect \
  --model-path "$MODEL" \
  --kv-dtype bf16 \
  --available-kv-memory-gib 60 \
  --capability-probe artifacts/my_model_load_smoke.json \
  --output artifacts/my_model_manifest.json
```

验证：

```bash
jq '{vllm_load_status, quantization_capabilities,
  vllm_capability_probe}' artifacts/my_model_manifest.json
```

这样日常调度读取一个 manifest 即可；排障时仍能沿 `artifact` 字段查看完整日志。

## 8. 为什么必须指定 runtime Python

项目根 Python 可以运行轻量 CLI，但 vLLM 位于 `.venv-vllm`。probe 因此显式接收
`--runtime-python`，并在该解释器中导入 torch/vLLM。探测器还做两件容易遗漏的事：

1. 保留 venv 的 `python` symlink 路径，不 resolve 成 base interpreter；
2. 把 venv 的 `bin/` 前置到 `PATH`，让 FlashInfer 找到 venv 中的 `ninja`。

仅执行 `/path/to/venv/bin/python` 不等于 shell 中完成 `source venv/bin/activate`；外部可执行
程序的查找仍依赖 `PATH`。

## 9. 常见失败

### 9.1 `No module named vllm`

先运行：

```bash
"$VLLM_PYTHON" -c 'import vllm; print(vllm.__version__)'
```

若这里成功但 probe 失败，检查 artifact 的 `probe_process.command[0]` 是否仍是 venv 路径，
而不是 symlink 指向的 base Python。

### 9.2 `No such file or directory: ninja`

```bash
test -x "$(dirname "$VLLM_PYTHON")/ninja"
```

当前实现会把该目录加到子进程 `PATH`。如果仍失败，查看 `probe_process.stdout` 中 FlashInfer
JIT 的根因，不要只看外层 `Engine core initialization failed`。

### 9.3 后端注册但 checkpoint 不声明格式

这是正常的不匹配结论。换成真正量化并带正确 `quantization_config` 的 checkpoint 后重跑；
不要修改 BF16 模型的 config 冒充量化权重，因为文件 tensor layout 并没有改变。

### 9.4 load smoke OOM

先确认没有其他 GPU 进程，再降低 `gpu-memory-utilization` 或 `max-model-len`。如果模型权重本身
单卡放不下，应该使用 TP load smoke；当前 G03 的 Single smoke 只针对本机 0.5B checkpoint。

## 10. 实验记录模板

```text
Git commit：
Checkpoint 完整路径：
Checkpoint quantization_config：
Runtime Python：
Python / torch / CUDA / vLLM 版本：
GPU 名称与 compute capability：
架构是否注册：
FP8/AWQ/GPTQ runtime 支持：
Checkpoint 声明格式：
Load smoke 状态和耗时：
生成 token 数：
正式 artifact：
失败 artifact 与根因：
不能外推的边界：
```

## 11. 练习与验收

1. 解释 `runtime_format_supported=true` 与 `checkpoint_loadable_as_this_format=false` 如何同时成立。
2. 从 artifact 找到 vLLM 版本、GPU compute capability 和 FP8 最低门槛。
3. 不加载模型运行一次 probe，确认 `vllm_load_status=not_run`，并说明它不能替代 smoke。
4. 找一个真正带 `quantization_config` 的 checkpoint，只做静态 inspect，判断其归一化格式。
5. 从正式 probe 的 stdout 定位权重加载耗时和 KV capacity，验证结果不是模拟值。

能够清楚区分“格式声明、运行时支持、硬件支持、架构支持、真实加载”五件事，才算完成本章。
