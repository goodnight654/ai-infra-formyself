# G03 Model Registry 与 vLLM Capability Probe 报告

日期：2026-07-15

## 结论

Model Registry 现在同时记录 checkpoint 静态结构、量化声明、当前 vLLM 版本的格式注册、
GPU compute capability 门槛、架构兼容性和真实加载结果。正式 probe 绑定实现 commit
`ab9ab5dc5a659f3ee06b8417f7a69327442fde7d`。

当前 Qwen2.5-0.5B-Instruct checkpoint 是未量化 BF16 权重。vLLM 0.25.1 在两张 compute
capability 12.0 的 RTX PRO 6000 Blackwell 上注册了 FP8、AWQ、GPTQ 后端，Qwen2 架构也在
registry 中；因此运行时和硬件支持这些格式。但当前 checkpoint 没有声明任何一种量化格式，
所以三项 `checkpoint_loadable_as_this_format` 都是 `false`。这一区分避免把“后端支持”写成
“当前 BF16 文件已经是 AWQ/GPTQ/FP8”。

## 版本绑定能力矩阵

| 格式 | vLLM 注册 | 最低 compute capability | 当前 GPU 12.0 | Qwen2 架构 | 当前 checkpoint 声明 | 结论 |
| --- | --- | ---: | --- | --- | --- | --- |
| FP8 | 是 | 7.5 | 通过 | 通过 | 否 | 运行时可支持；当前文件不是 FP8 |
| AWQ | 是 | 7.5 | 通过 | 通过 | 否 | 运行时可支持；当前文件不是 AWQ |
| GPTQ | 是 | 6.0 | 通过 | 通过 | 否 | 运行时可支持；当前文件不是 GPTQ |

版本证据来自正在执行 smoke 的 venv，而不是根 Python：Python 3.13.13、PyTorch
2.11.0+cu129、CUDA 12.9、vLLM 0.25.1。`artifacts/model_manifest.json` 只嵌入摘要；完整
子进程 stdout/stderr 保存在 `artifacts/g03_model_capability_probe.json`。

## 真实加载 smoke

探测器以 Single GPU、eager、`max_model_len=128`、显存比例 0.10 启动 vLLM，使用真实本地
Qwen2.5-0.5B-Instruct 权重并生成一个 token。结果：

- vLLM 成功解析 `Qwen2ForCausalLM`；
- 0.92 GiB checkpoint 权重完成加载；
- 引擎报告 732,864-token KV capacity；
- 7 个 prompt token 输入，成功生成 1 个 completion token；
- 探测器端到端耗时 8.267 秒；
- `vllm_load_status=load_and_generate_ok`。

这证明当前 BF16 checkpoint 可由该 vLLM 版本真实加载并执行生成。它没有证明不存在于本机的
FP8/AWQ/GPTQ checkpoint 也已经逐个完成加载；未来加入对应 checkpoint 时应再次运行同一
probe，并要求 `checkpoint_declares_format=true` 和 load smoke 同时通过。

## 失败边界

正式成功前保留了两次未污染正式结果的失败：

1. `artifacts/g03_runtime_python_symlink_failure.json`：对 venv Python 做 symlink resolve 后，
   命令退化为 base interpreter，报 `No module named 'vllm'`；
2. `artifacts/g03_runtime_path_failure.json`：保持 venv interpreter 后已加载权重，但 venv 的
   `ninja` 不在 `PATH`，FlashInfer warmup 失败。

修复后的父进程既保留 venv launcher 路径，也把其 `bin/` 前置到子进程 `PATH`。两个失败
artifact 说明“指定 Python 路径”不等于“完整激活该运行环境”。

## 证据入口

- `artifacts/model_manifest.json`：统一模型结构、KV 数学与 capability 摘要；
- `artifacts/g03_model_capability_probe.json`：正式运行时、格式、架构、GPU 与 load smoke；
- `tests/unit/test_model_registry.py`：量化别名、manifest 合并与 KV/结构测试；
- `tests/unit/test_model_capability.py`：runtime 子进程、venv symlink 与 PATH 回归测试。
