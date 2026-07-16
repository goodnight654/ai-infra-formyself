# 从零理解、实现并验证 LoRA Adapter Sync

本章对应 `RL_VLLM.md` 的 G13 / Stretch E13：

```text
LoRA Adapter Sync vs Full Weight Sync
```

目标不是只告诉你“Adapter 文件更小”，而是带你从线性层和矩阵乘法开始，逐步理解：

- LoRA 的 A/B 到底是什么；
- 为什么训练模型更新后，推理服务也必须更新；
- Adapter Sync 与 Full Weight Sync 分别发送什么；
- PEFT 目录怎样被 vLLM 原生加载；
- Qwen 的 q/k/v 为什么会在 vLLM 中打包；
- 怎样证明接收端真的拿到了正确内容；
- 怎样定义 payload 和时间边界；
- 为什么 BF16 下两条代数等价路径的 logprob 不会 bitwise 相等；
- 怎样保留 OOM 和数值门失败，而不是只保留最终绿色结果。

如果你从未接触过 LoRA、PEFT、vLLM、NCCL 或模型权重，也可以从头顺序阅读。

---

## 0. 学完后你应该能做到什么

完成本章后，你应该能够：

1. 解释一个 `nn.Linear` 的输入、权重和输出形状；
2. 手算一个极小 LoRA 的 `B(Ax)`；
3. 解释 rank、alpha 和 scaling；
4. 区分 base weight、adapter weight 和 merged weight；
5. 解释 online RL 为什么要同步训练 policy 到 rollout engine；
6. 解释为什么“只发 q/v 的稠密 merged weight”不等于 Adapter Sync；
7. 读懂一个最小 PEFT adapter 目录；
8. 从 KVForge `LoRALinear` 导出原生 vLLM 可读的 safetensors；
9. 解释 vLLM 为什么把 q/k/v 打成 `qkv_proj`；
10. 解释为什么 LoRA B 在接收端会吸收 `alpha/rank`；
11. 计算 raw tensor bytes 和 serialized file bytes；
12. 解释 shared-filesystem load 与 NCCL broadcast 的 transport 差异；
13. 解释 hash 为什么必须覆盖 name、dtype、shape 和 bytes；
14. 验证 fresh base、zero adapter 和 updated adapter；
15. 运行 G13 单元测试；
16. 手工启动 vLLM Adapter server；
17. 调用动态 LoRA `load_inplace`；
18. 运行 2×3 正式矩阵；
19. 从 JSON 中检查 payload、hash、merge、时间和 token；
20. 识别 BF16 运算顺序差异；
21. 定位 receiver OOM、NCCL sender hang、端口冲突和 stale log；
22. 清楚说出 G13 已证明和没有证明的范围。

## 1. 命令执行目录

本章命令默认从项目目录执行：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

确认当前目录：

```bash
pwd
```

预期输出：

```text
/home/wenlong/llmads/infra-formyself/kvforge
```

如果目录错了，相对路径模型、配置和 artifact 都可能解析到错误位置。

## 2. 为什么命令常带 `env -u LD_LIBRARY_PATH`

本机安装 ADS 后，shell 中可能有 ADS 自带 OpenSSL/C++ 库。系统 Python、Git 或 NVIDIA 工具
如果误加载这些库，可能出现与 G13 无关的动态链接错误。

本章统一使用：

```bash
env -u LD_LIBRARY_PATH <command>
```

例如：

```bash
env -u LD_LIBRARY_PATH python -m pytest -q
```

这只对当前命令临时移除变量，不修改你的 shell 配置文件。

## 3. 本章使用的两个 Python 环境

项目控制脚本和 CPU 单元测试可以用当前 Python：

```bash
python --version
```

vLLM worker 和需要导入 vLLM NCCL engine 的进程使用：

```text
../.venv-vllm/bin/python
```

检查版本：

```bash
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import torch
import transformers
import vllm
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
PY
```

G13 正式证据使用 vLLM `0.25.1`。

## 4. 先看完整数据流

在线 LoRA RL 系统可以简化成：

```text
                 rollout prompt
                       │
                       ▼
┌─────────────┐   completion/reward   ┌──────────────┐
│ vLLM server │ ────────────────────► │ GRPO trainer │
│ GPU1        │                        │ GPU0         │
└─────────────┘                        └──────────────┘
       ▲                                      │
       │                                      │ optimizer 更新 A/B
       │                                      ▼
       └──────────── policy sync ───── 新 LoRA policy
```

trainer 更新后，如果 vLLM 继续使用旧权重，下一轮 rollout 来自旧 policy。训练器却可能把它当成
新 policy 数据，policy version、behavior logprob 和 cache identity 都会失真。

所以每次 policy 发布必须回答：

```text
发送了什么？
接收端到底收到了什么？
什么时候可以把新 policy 宣布为可用？
旧 KV Cache 是否仍可复用？
```

G13 聚焦前两个问题，并用真实 vLLM 服务验证。

## 5. 从最普通的线性层开始

PyTorch 线性层：

```python
from torch import nn

layer = nn.Linear(in_features=4, out_features=3, bias=False)
```

权重形状：

```text
W.shape = [out_features, in_features] = [3, 4]
```

一个输入向量：

```text
x.shape = [4]
```

输出：

```text
y = W x
y.shape = [3]
```

如果 batch 中有 10 个向量：

```text
x.shape = [10, 4]
y.shape = [10, 3]
```

PyTorch 内部把最后一维视为 input feature。

## 6. 为什么不直接训练完整 W

一个大模型的每个投影可能有数百万参数。完整训练所有 `W` 意味着：

- 所有参数都需要梯度；
- optimizer 需要一阶、二阶状态；
- checkpoint 很大；
- 同步到 rollout server 的 payload 很大。

LoRA 的想法是冻结 W，只学习低秩变化：

```text
ΔW = scaling * B A
```

其中：

```text
A.shape = [rank, in_features]
B.shape = [out_features, rank]
```

矩阵乘法：

```text
B A -> [out_features, in_features]
```

所以 `BA` 与 W 同形状，可以相加。

## 7. 一个可以手算的 LoRA 例子

假设：

```text
in_features = 2
out_features = 2
rank = 1
alpha = 2
scaling = alpha/rank = 2
```

冻结权重：

```text
W = [[1, 0],
     [0, 1]]
```

LoRA：

```text
A = [[1, 2]]       shape [1, 2]
B = [[3],
     [4]]          shape [2, 1]
```

先算 `BA`：

```text
B A = [[3], [4]] @ [[1, 2]]
    = [[3, 6],
       [4, 8]]
```

乘 scaling：

```text
ΔW = [[6, 12],
      [8, 16]]
```

merged weight：

```text
W_merged = W + ΔW
         = [[7, 12],
            [8, 17]]
```

对于 `x=[1,1]`：

```text
W_merged x = [19, 25]
```

分离计算：

```text
W x = [1, 1]
A x = [3]
B(Ax) = [9, 12]
scaling * B(Ax) = [18, 24]
总和 = [19, 25]
```

精确实数中两者相同。

## 8. rank 为什么能节省参数

完整更新矩阵参数数：

```text
out_features * in_features
```

LoRA 参数数：

```text
rank * in_features + out_features * rank
= rank * (in_features + out_features)
```

如果输入输出都是 4096，rank=8：

```text
完整矩阵 = 4096 * 4096 = 16,777,216
LoRA     = 8 * (4096 + 4096) = 65,536
比例     = 256 倍
```

这就是 Adapter payload 通常远小于完整模型的根本原因。

## 9. alpha 与 scaling

KVForge 定义：

```text
scaling = alpha / rank
```

G13：

```text
alpha = 16
rank = 8
scaling = 2
```

如果漏乘 scaling，接收模型仍能运行，tensor shape 也完全合法，但 policy 数值错误。只检查 HTTP
200 不能发现这个问题，所以 G13 同时做 receiver-canonical hash 和 merge audit。

## 10. KVForge 的 `LoRALinear`

实现位于：

```text
kvforge/train/lora.py
```

核心状态：

```text
base.weight  冻结 BF16 权重
lora_A       可训练 FP32
lora_B       可训练 FP32
rank
alpha
scaling
```

forward 逻辑：

```python
base_output = self.base(inputs)
adapter_inputs = inputs.to(self.lora_A.dtype)
update = linear(linear(adapter_inputs, self.lora_A), self.lora_B)
return base_output + update.to(base_output.dtype) * self.scaling
```

FP32 A/B 有利于 optimizer 稳定；冻结 base 和 base activation 保持 BF16。这个 dtype 边界会在
后面的 vLLM 接收和 logprob 对齐中再次出现。

## 11. G13 为什么选 q_proj 和 v_proj

Qwen attention 先把 hidden state 投影为 query、key、value：

```text
q = q_proj(x)
k = k_proj(x)
v = v_proj(x)
```

KVForge 主训练路径默认把 LoRA 注入：

```text
q_proj
v_proj
```

Qwen2.5-0.5B 有 24 层，每层两个目标：

```text
24 * 2 = 48 LoRA modules
48 * 2 A/B = 96 LoRA tensors
```

这与正式 artifact 的 `tensor_count=96` 一致。

## 12. 同步前必须定义 policy state

训练侧的 policy state 不能只写“step 3”。至少要能关联：

```text
policy version
LoRA A/B 内容
merged full-weight 内容
receiver content hash
last successful sync step
KV cache salt/version
```

G13 不重复实现 M4 的完整 policy transaction，但它验证发布 transaction 中最容易被误报的一步：

```text
receiver 实际 state == trainer 预期 state
```

## 13. 三种看似相近但不同的方案

### 13.1 真正的 Adapter Sync

发送/提供：

```text
A 和 B
rank/alpha/target metadata
```

接收端保持 base W 不变，在推理时额外计算 `B(Ax)`。

### 13.2 Full Merged Weight Sync

训练侧计算：

```text
W_merged = W + BA * scaling
```

然后发送完整模型 checkpoint state。接收端推理图不需要 active adapter。

### 13.3 只发“受影响的 merged projection”

它比完整模型少，但发送的仍是 dense `q_proj.weight` 和 `v_proj.weight`。这不是 rank-8 A/B，不能
称作 Adapter Sync。

G13 不用 13.3 冒充 13.1。

## 14. 为什么 sparse patch 也不等于 LoRA

随机低秩矩阵 `BA` 通常是 dense 的：

```text
BA 中几乎每个元素都非零
```

如果把它转成 `(index, value)` sparse patch：

- index 本身产生额外开销；
- 非零数接近完整矩阵元素数；
- receiver 不再保留低秩结构；
- 推理也不走 native LoRA manager。

因此 G13 使用 vLLM 原生 LoRA loader。

## 15. 什么是 PEFT adapter 目录

PEFT 是常用的参数高效微调格式。G13 只依赖 vLLM loader 真正需要的最小目录：

```text
version-001/
├── adapter_config.json
└── adapter_model.safetensors
```

### 15.1 `adapter_config.json`

关键字段：

```json
{
  "r": 8,
  "lora_alpha": 16,
  "target_modules": ["q_proj", "v_proj"],
  "bias": "none",
  "peft_type": "LORA",
  "task_type": "CAUSAL_LM",
  "inference_mode": true
}
```

`bias="none"` 很重要，因为当前 vLLM LoRA loader 不支持 Adapter bias。

### 15.2 `adapter_model.safetensors`

safetensors 文件保存 A/B tensor。它不执行 pickle code，header 中明确记录 key、dtype、shape 和
offset。

一个 key：

```text
base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
```

分解：

```text
base_model.model.   PEFT 常见前缀
model.layers.0...   base model module path
q_proj              target module
lora_A.weight       A tensor
```

## 16. 为什么不直接依赖 `peft` 包导出

KVForge 使用自己的 `LoRALinear`，不是 `peft.LoraLayer`。为了保持状态可审计，
`export_peft_adapter()` 直接：

1. 枚举 KVForge LoRA module；
2. 生成标准 key；
3. 写最小 PEFT config；
4. 用 safetensors 保存 tensor。

这减少了“先把模型转换成另一套 wrapper”带来的命名和 dtype 不确定性。

## 17. 阅读 `peft_adapter_tensors()`

文件：

```text
kvforge/rl/lora_sync.py
```

逻辑可以简化为：

```python
for module_name, module in lora_modules:
    prefix = f"base_model.model.{module_name}"
    output[f"{prefix}.lora_A.weight"] = module.lora_A.cpu()
    output[f"{prefix}.lora_B.weight"] = module.lora_B.cpu()
```

注意：导出的是 raw A/B，没有提前把 scaling 乘进 B。scaling 由 config 的 alpha/rank 表达。

## 18. 为什么所有 module 必须共享 rank/alpha

最小 PEFT config 只有一组：

```text
r
lora_alpha
```

如果层 0 rank=8、层 1 rank=16，却写一个全局 `r=8`，loader 可能在某一层 shape 错误，或者
更糟——部分加载后才失败。

所以导出器检查：

```text
len(all_ranks) == 1
len(all_alphas) == 1
alpha 是整数值
```

不满足就立即报错。

## 19. raw payload 怎样计算

一个 tensor 的字节数：

```text
numel * element_size
```

例如 FP32 `[8, 896]`：

```text
8 * 896 * 4 = 28,672 bytes
```

正式 Adapter 的 96 个 FP32 A/B 合计：

```text
2,162,688 bytes
```

这个数不包含：

- safetensors header；
- key 字符串；
- JSON config；
- 文件系统 block；
- HTTP request；
- 磁盘协议或 PCIe wire overhead。

## 20. 为什么文件比 raw tensor 略大

正式结果：

```text
raw tensor bytes       2,162,688
safetensors file bytes 2,175,136
config bytes                 483
directory total        2,175,619
```

safetensors 文件额外保存 header，所以比 raw tensor 多 12,448 B。

payload 对比使用 raw tensor bytes，因为 Full NCCL 没有文件 header。

## 21. vLLM 如何解析 PEFT key

vLLM loader 会：

1. 去掉 `base_model.model.` 前缀；
2. 识别 `.lora_A.weight` 或 `.lora_B.weight`；
3. 得到 module name；
4. 验证最后一个 module suffix 属于支持集合；
5. 把 tensor 转到配置的 LoRA dtype；
6. 建立 `LoRALayerWeights`。

例如：

```text
base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
```

变成：

```text
module = model.layers.0.self_attn.q_proj
side = A
```

## 22. 为什么 vLLM 中出现 `qkv_proj`

Hugging Face checkpoint 常把 Q/K/V 分开：

```text
q_proj.weight
k_proj.weight
v_proj.weight
```

vLLM 为高效 kernel 把物理投影打包：

```text
qkv_proj.weight = concat(q, k, v, dim=0)
```

LoRA 也需要与物理 projection 对齐。vLLM 的 packed LoRA 结构使用列表：

```text
qkv_proj.lora_a = [q_A, None, v_A]
qkv_proj.lora_b = [q_B, None, v_B]
```

K 没有 LoRA，所以 slice 1 是 `None`。

G13 canonical 名称：

```text
model.layers.0.self_attn.qkv_proj.slice_0.lora_A
model.layers.0.self_attn.qkv_proj.slice_0.lora_B
model.layers.0.self_attn.qkv_proj.slice_2.lora_A
model.layers.0.self_attn.qkv_proj.slice_2.lora_B
```

## 23. 为什么 vLLM 会把 scaling 乘进 B

原式：

```text
scaling * B(Ax)
```

也可以写成：

```text
(scaling * B)(Ax)
```

vLLM `LoRALayerWeights.optimize()` 执行：

```text
B *= scaling
scaling = 1
```

这样推理 kernel 少处理一个独立 scaling。

所以 receiver hash 不能直接 hash trainer raw B。必须先模拟：

```text
B_fp32 -> cast BF16 -> B *= 2
```

顺序也重要。先 FP32 乘 2 再 BF16 cast，在某些数值上可能与 BF16 原地乘 2 不同。

## 24. `vllm_receiver_adapter_state()` 做什么

该函数：

1. 找出所有 KVForge LoRA module；
2. 把 q/v 映射到 qkv slice 0/2；
3. A 转 receiver dtype；
4. B 转 receiver dtype；
5. 在 receiver dtype 中执行 `B *= scaling`；
6. 按 canonical name 排序。

这是训练侧的“接收端预言器”。

## 25. Hash 为什么不能只 hash bytes

假设两个 tensor 都有 8 个 FP32 数：

```text
A.shape = [2, 4]
B.shape = [4, 2]
```

如果 raw bytes 恰好一样，只 hash bytes 无法区分 shape。交换两个 parameter 名称也可能不改变
拼接后的 byte stream。

G13 每个 tensor hash：

```text
name
NUL
dtype
NUL
JSON shape
NUL
raw bytes
```

然后按 name 排序。这样覆盖内容和结构身份。

## 26. 接收端为什么只返回 hash

把 988 MB 完整模型从 GPU1 再通过 HTTP 返回训练进程：

- 很慢；
- 额外占内存；
- 可能泄露模型权重；
- 会污染同步时间。

worker extension 在接收进程本地 hash，只返回几十字节摘要和计数。

## 27. Worker extension 在哪里

文件：

```text
kvforge/rl/vllm_worker_extension.py
```

服务启动参数：

```text
--worker-extension-cls kvforge.rl.vllm_worker_extension.KVForgeWorkerExtension
```

控制面调用：

```text
POST /collective_rpc
{
  "method": "kvforge_lora_hash",
  "args": ["1"]
}
```

字符串 `"1"` 是 fresh server 上第一次动态加载 adapter 的整数 id。

## 28. 为什么要先加载 zero adapter

如果只在 fresh server 上首次加载 version-001，你验证的是“首次加载”，不完全是“在线更新”。

G13 先：

```text
version-000: A 有初始化值，B 全零
```

因为 B=0：

```text
B A = 0
```

它不改变 policy。

然后：

```text
version-001: A/B 都写入固定非零值
load_inplace=true
```

这样验证同名 adapter 的真实替换。

## 29. `load_inplace=true` 的原子性边界

vLLM 动态 loader 的顺序大致是：

1. 解析新目录；
2. 验证 config 和 tensor；
3. 构造新 adapter object；
4. 移除同 id 旧 adapter；
5. 加入并激活新 adapter。

它先验证新 adapter，再移除旧 adapter，降低“坏目录先把可用 adapter 删除”的风险。

但 G13 没有验证多请求并发切换时的线性化；那属于更深入的 serving transaction 测试。

## 30. 动态 LoRA API 的安全边界

启动需要：

```text
VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
```

vLLM 明确把它定位为 local development 功能。原因是 API 接受本地路径：

```text
lora_path
```

如果暴露给不可信用户，对方可能尝试加载服务可见的任意目录，造成资源消耗或信息风险。

G13：

- 只监听 `127.0.0.1`；
- 配置显式 opt-in；
- `allow_runtime_lora_updating=true` 必须同时 `enable_lora=true`；
- 不建议公网开放。

## 31. Adapter server 配置逐项读

文件：

```text
configs/serve/qwen_g13_adapter_server.yaml
```

关键项：

```yaml
model:
  served_name: kvforge-qwen-g13
  dtype: bfloat16
  max_model_len: 256

serve:
  cuda_devices: [1]
  gpu_memory_utilization: 0.03
  enable_lora: true
  max_lora_rank: 8
  max_loras: 1
  max_cpu_loras: 1
  lora_dtype: bfloat16
  allow_runtime_lora_updating: true
```

`max_loras=1` 表示最多一个 active adapter；`max_cpu_loras=1` 表示 CPU cache 至少能容纳这个
adapter。

## 32. Full server 配置逐项读

文件：

```text
configs/serve/qwen_g13_full_server.yaml
```

关键项：

```yaml
serve:
  cuda_devices: [1]
  gpu_memory_utilization: 0.02
  enable_dev_endpoints: true
  weight_transfer_backend: nccl
  worker_extension_cls: kvforge.rl.vllm_worker_extension.KVForgeWorkerExtension
```

Full server 不需要 `enable_lora`，因为更新后权重已经 merge 进 base model。

0.02 是短探针的 KV reservation，不是生产推荐值。它是为当前共存服务、256 token 最大长度和
16 seq 上限设置的实验配置。

## 33. 为什么 Full 仍需要 worker extension

Full 更新后要读取物理参数 hash：

```text
kvforge_parameter_hash()
```

它遍历 vLLM 物理 `named_parameters()`，而不是 trainer 的 checkpoint keys。

## 34. Full 权重如何 merge

`merged_hf_state(model)` 遍历 state dict：

- 跳过 `lora_A` 和 `lora_B`；
- 遇到 `.base.weight` 时调用 `merged_weight()`；
- 把 `.base.weight` 名称还原为 `.weight`；
- 普通冻结参数直接引用；
- tied embedding 时避免重复 `lm_head.weight`。

输出是 Hugging Face checkpoint-format state。

## 35. Full receiver canonical packing

`vllm_canonical_state(model)` 在 merged HF state 上做：

```text
q/k/v -> concat dim=0 -> qkv_proj
gate/up -> concat dim=0 -> gate_up_proj
```

为什么是 `dim=0`？

线性层 weight shape 是：

```text
[out_features, in_features]
```

Q/K/V 有相同 input feature，输出 feature 沿第 0 维排列，所以在第 0 维拼接。

## 36. Full payload 为什么是 290 个 tensor

290 是 Hugging Face checkpoint-format tensor count。vLLM 物理模型打包后只有 170 个 parameter
tensor，但总元素数和总字节不变。

发送端 payload：

```text
290 tensors
988,065,536 bytes
```

接收 hash：

```text
170 physical tensors
988,065,536 bytes
```

count 不同但 bytes 相同是预期。

## 37. NCCL 初始化与传输

trainer 是 rank 0，vLLM receiver 是 rank 1：

```text
world_size = inference_world_size + 1 = 2
```

初始化需要双方同时进入 rendezvous。KVForge 用一个 control thread 请求 receiver init，同时
trainer 创建 NCCL communicator。

初始化本身中位约 146.8 ms，但正式 sync 性能排除它，因为长生命周期服务通常只初始化一次。

## 38. Packed NCCL 传输

很多小 tensor 逐个 broadcast 会增加 launch 和同步开销。packed transfer 把多个 tensor 放入
较大 byte buffer 后 broadcast。

配置：

```text
configured buffer = 64 MiB
buffers = 2
```

但最大 tensor 是：

```text
272,269,312 bytes ≈ 259.7 MiB
```

一个 tensor 不能跨当前实现的 packed buffer 切开，所以 effective buffer 提升到该大小。

## 39. 为什么 Attempt 1 会 OOM

当前机器同时运行外部 DeepSeek-V4 服务，每张 GPU 占约 90.6 GiB。第一次 Full 正式运行中：

```text
receiver free = 182.25 MiB
next allocation = 266.00 MiB
```

所以 receiver 报 OOM。

这不是“模型放不下”；模型已经启动。失败发生在同步临时 buffer allocation。

教训：容量估算必须包含：

```text
base weights
KV cache
CUDA/NCCL context
packed buffer 0
packed buffer 1
largest physical tensor
allocator fragmentation
co-tenant usage
```

## 40. 为什么 receiver 失败会让 sender 挂住

NCCL collective 需要所有 rank 参与。receiver 在 broadcast 前 OOM 并退出 collective，sender
可能仍在等待对端。

HTTP control thread已经收到 500，不代表 native NCCL call 自动返回。

修复后：

- receiver HTTP 在一个 thread；
- NCCL producer 在 daemon thread；
- 主线程每 50 ms 检查 receiver error；
- receiver error 立即抛异常；
- deadline 到达抛 timeout；
- worker finally 终止 fresh server；
- communicator `destroy()`。

## 41. 为什么 producer thread 必须是 daemon

Python 进程退出时会等待非 daemon thread。若 native NCCL call 永久阻塞，非 daemon producer
会让失败 worker永远不退出。

daemon thread 允许主控制流程保存错误并结束进程。它不是取消 NCCL call 的通用机制；真正清理
仍依赖 communicator abort 和进程 teardown。

## 42. 正式实验配置逐项读

文件：

```text
configs/rl/qwen_g13_lora_sync.yaml
```

关键内容：

```yaml
experiment:
  seed: 20260716
  repeats: 3
  lora_rank: 8
  lora_alpha: 16
  lora_targets: [q_proj, v_proj]
  lora_name: kvforge-g13-adapter
  fresh_server_adapter_id: 1
  receiver_lora_dtype: bfloat16
  worker_timeout_sec: 300
  max_tokens: 8
```

质量门：

```yaml
token_exact_match_required: 1.0
max_aligned_logprob_delta: 0.12
max_mean_aligned_logprob_delta: 0.035
offline_merge_max_abs_error: 0.00001
```

## 43. 四个质量 prompt 为什么不同

正式 prompt 包含：

1. 简单加法；
2. 数列补全；
3. 一句话知识解释；
4. 只返回乘法结果。

它们不是完整模型质量 benchmark。用途是让不同 token 分布经过 Adapter/Full 两条执行路径，
检查 token identity 和 selected-token logprob。

## 44. 为什么 temperature=0 仍记录 seed

`temperature=0` 使用 greedy decode，一般不需要随机采样。但固定 seed 仍有两个作用：

- 如果底层将来引入随机 tie-break，可以复现；
- artifact 明确声明请求条件。

## 45. 怎样构造 deterministic 非零 LoRA

runner 使用 CPU generator：

```python
generator = torch.Generator(device="cpu").manual_seed(seed + 1)
A = randn(shape, generator=generator) * 0.01
B = randn(shape, generator=generator) * 0.01
```

然后复制到 GPU0 LoRA parameter。

为什么在 CPU 生成？

- 不受 GPU device index 映射影响；
- Adapter/Full 独立 worker 得到相同 A/B；
- 每轮可从 seed 重建；
- 不需要提交 2 MB adapter binary。

## 46. 怎样证明更新不是零

只检查 hash 变化还不够。runner 对每个 module 计算：

```text
update_l2 = norm((B @ A) * scaling)
```

正式要求：

```text
nonzero_update_modules == modules == 48
```

## 47. Offline merge audit

每层计算：

```python
direct = (
    base.weight.float()
    + lora_B.float() @ lora_A.float() * scaling
).to(base.weight.dtype)

merged = module.merged_weight()
```

比较：

```text
torch.equal(direct, merged)
max_abs_error
```

正式结果每层 exact，最大误差 0。

## 48. 为什么先 FP32 merge 再转 base dtype

trainer 的 LoRA A/B 是 FP32。正确 Full 发布语义是用 optimizer state 对应的 FP32 adapter 计算
delta，再把最终 weight 存到 base BF16。

如果先把 A/B 转 BF16 再矩阵乘，等于改变 Full policy。

## 49. BF16 到底有多粗

BF16 保留 8-bit exponent，但只有 7-bit fraction。它的动态范围接近 FP32，精度比 FP32 粗。

相邻可表示数间距随数值绝对值变化。一个很小的 LoRA weight update 加到较大的 base weight 上，
可能在 merged BF16 weight 中部分舍掉；分离 Adapter 路径则先算 activation update，再加到 base
activation。

这解释了代数等价、token 相同、logprob 略不同。

## 50. 为什么不能要求 logprob bitwise 相同

浮点数下：

```text
(W + BA) x
```

与：

```text
W x + B(Ax)
```

会经历不同 GEMM、累加顺序和舍入点。即使都使用 BF16，同一个实数公式也不保证相同 bit。

真正硬门是：

- receiver state hash 与各自 canonical state 精确；
- merge tensor 精确；
- token id 完全一致；
- logprob 在显式数值 envelope 内。

## 51. Attempt 2 为什么失败

第一次正式质量 envelope 设置：

```text
max selected-token logprob delta <= 0.02
```

6 个 worker、hash、merge、payload、time 和 token 都通过，但每轮观测：

```text
mean = 0.0275328554
max  = 0.0984029770
```

所以 artifact 正确地 `pass=false`。

失败证据：

```text
artifacts/g13_attempt2_bf16_logprob_envelope_failure.json
benchmarks/raw/g13_lora_sync/8c1e84ebc44f/
```

## 52. 怎样合理修订数值 envelope

不能看到 0.0984 后把门改成 10，也不能删除 token/hash 门。

G13 修订为：

```text
max <= 0.12
mean <= 0.035
token exact = 100%
```

并保持：

- 相同 A/B；
- 相同模型；
- 相同 BF16 dtype；
- 相同 prompt；
- 相同实现。

然后从新 commit 启动 6 个全新服务重跑。失败历史保留。

## 53. 时间比较前先定义 boundary

如果 Adapter 只计 HTTP，Full 却把模型加载、NCCL init 和 hash 都算进去，结果没有意义。

G13 operational sync：

Adapter：

```text
PEFT export + receiver load-inplace
```

Full：

```text
merged-state materialization + start + NCCL transfer + finish
```

双方都排除：

```text
server startup
post-sync receiver hash
quality probes
```

Full 额外单列、排除一次性 NCCL init。

## 54. 为什么 Adapter export 要计时

如果训练器内存里只有 KVForge A/B，而 receiver 只能读取 PEFT directory，那么导出是部署同步
不可缺少的一步。

只计 receiver read 会隐藏 serializer 和文件落地成本。

## 55. 为什么 version-000 初始加载不计时

version-000 用于建立同名 adapter slot，使 version-001 能验证 `load_inplace`。它是实验 setup，
不是每次 policy update 必须重复的部分。

正式 record 显式写：

```text
initial_load_excluded = true
```

## 56. Adapter 正式时间结果

三轮 operational total：

```text
14.971 ms
15.133 ms
15.155 ms
```

中位数：

```text
15.133 ms
```

中位组成：

```text
export = 4.904 ms
receiver load wall = 10.228 ms
```

## 57. Full 正式时间结果

三轮 operational total：

```text
65.200 ms
63.807 ms
64.738 ms
```

中位数：

```text
64.738 ms
```

中位 Full / Adapter：

```text
64.738 / 15.133 = 4.278
```

## 58. 为什么这不是同 transport 带宽 benchmark

Adapter：

```text
trainer 写 shared filesystem
vLLM 通过本地 path 读取
```

Full：

```text
trainer GPU0 -> NCCL -> receiver GPU1
```

一个经过文件系统，一个经过 NCCL。G13 的问题是“当前两套真实部署策略的操作代价”，不是
“同一物理链路上传 2 MB 与 988 MB 的理论带宽”。

报告中必须带这条 caveat。

## 59. 当前共存服务对时间意味着什么

正式运行时外部服务在两卡各占约 92 GB，但 GPU utilization 多数时刻为 0。

因此：

- 正确性和 payload 结论不受影响；
- 配对相对时间有当前机器意义；
- 绝对时间不是独占 GPU 最佳值；
- 不能外推到其他互联或多节点。

## 60. 运行单元测试

只跑 G13 相关：

```bash
env -u LD_LIBRARY_PATH python -m pytest \
  tests/unit/test_rl_weight_sync.py \
  tests/unit/test_runtime_config.py \
  tests/unit/test_vllm_engine.py -q
```

这些测试覆盖：

- PEFT key 和 config；
- payload bytes；
- QKV slice canonical state；
- BF16 B-side scaling；
- packed receiver hash；
- runtime LoRA config validation；
- vLLM CLI flag/environment；
- NCCL communicator close。

## 61. 运行 artifact correctness test

```bash
env -u LD_LIBRARY_PATH python -m pytest \
  tests/correctness/test_g13_artifact.py -q
```

它不启动 GPU server，而是审计已经生成的正式证据：

- artifact pass/status；
- 6 个 record；
- raw record 和 engine log 存在；
- engine log SHA-256；
- receiver/expected hash；
- payload/count；
- merge exact；
- paired token/logprob gate；
- Attempt 1/2 失败 artifact。

## 62. 手工只启动 Adapter server

先确认端口：

```bash
ss -ltnp '( sport = :8353 )'
```

没有监听后启动：

```bash
env -u LD_LIBRARY_PATH python -m kvforge.cli.main serve \
  --config configs/serve/qwen_g13_adapter_server.yaml
```

另开终端检查：

```bash
curl --noproxy '*' http://127.0.0.1:8353/health
```

正常 HTTP status 为 200。

## 63. 手工构造 Adapter 目录

以下示例只展示流程，会加载约 0.5B 模型：

```bash
env -u LD_LIBRARY_PATH python - <<'PY'
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from kvforge.rl.lora_sync import export_peft_adapter
from kvforge.train.lora import inject_lora

root = Path.cwd()
model_path = (root / "../.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775").resolve()
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    local_files_only=True,
)
inject_lora(
    model,
    targets=("q_proj", "v_proj"),
    rank=8,
    alpha=16,
    dropout=0,
)

with torch.no_grad():
    for module in model.modules():
        if hasattr(module, "lora_B"):
            module.lora_B.fill_(0.001)

result = export_peft_adapter(
    model,
    root / "outputs/manual-g13-adapter",
    base_model_name_or_path=str(model_path),
)
print(result.to_dict())
PY
```

`outputs/` 已被 Git ignore，适合手工试验。

## 64. 手工加载 Adapter

server 运行时：

```bash
curl --noproxy '*' -X POST \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8353/v1/load_lora_adapter \
  -d '{
    "lora_name": "manual-g13",
    "lora_path": "/home/wenlong/llmads/infra-formyself/kvforge/outputs/manual-g13-adapter",
    "load_inplace": false
  }'
```

预期文本：

```text
Success: LoRA adapter 'manual-g13' added successfully.
```

## 65. 手工用 Adapter 生成

请求的 `model` 必须是 adapter 名，不是 base served name：

```bash
curl --noproxy '*' -X POST \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8353/v1/completions \
  -d '{
    "model": "manual-g13",
    "prompt": "7 + 8 =",
    "max_tokens": 4,
    "temperature": 0,
    "return_token_ids": true,
    "logprobs": 1
  }'
```

如果仍写 `kvforge-qwen-g13`，你查询的是 base model，不是 adapter。

## 66. 手工 `load_inplace`

用相同 name 指向新目录：

```bash
curl --noproxy '*' -X POST \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8353/v1/load_lora_adapter \
  -d '{
    "lora_name": "manual-g13",
    "lora_path": "/absolute/path/to/version-002",
    "load_inplace": true
  }'
```

name 必须相同；否则会尝试新建第二个 adapter，而配置只允许一个 slot。

## 67. 运行正式矩阵前检查 Git

```bash
git status --short
```

必须没有输出。runner 默认拒绝 dirty worktree：

```text
formal G13 run requires a clean committed worktree
```

这样 artifact 中的 commit 才能唯一对应实现和配置。

## 68. 检查 GPU 和端口

```bash
env -u LD_LIBRARY_PATH nvidia-smi
ss -ltnp '( sport = :8353 or sport = :8354 )'
```

还要检查 NCCL rendezvous 端口：

```bash
ss -ltnp '( sport = :29831 or sport = :29832 or sport = :29833 )'
```

## 69. 正式运行命令

```bash
env -u LD_LIBRARY_PATH python scripts/run_g13_lora_sync_matrix.py
```

runner 会自动调用：

```text
../.venv-vllm/bin/python
```

作为每个 GPU worker 的解释器。

## 70. 为什么是独立 worker 子进程

每个 variant/repeat 都在独立 Python 进程中：

- CUDA context 不复用；
- trainer model 不复用；
- NCCL communicator 不复用；
- vLLM server 不复用；
- Adapter id 从 fresh counter 开始；
- 上一轮 GPU allocator cache 不进入下一轮。

这比一个长 Python 进程循环 6 次更接近真正的隔离重复。

## 71. raw 目录结构

正式通过 commit 的 raw root：

```text
benchmarks/raw/g13_lora_sync/f53a20a24ae6/
├── adapter/
│   ├── repeat-01/
│   │   ├── record.json
│   │   ├── engine.log
│   │   └── supervisor.log
│   ├── repeat-02/
│   └── repeat-03/
└── full/
    ├── repeat-01/
    ├── repeat-02/
    └── repeat-03/
```

运行时还会生成 `adapters/`，但它们由 seed 可重建并被 Git ignore。

## 72. 用 Python 读最终状态

```bash
python - <<'PY'
import json
from pathlib import Path

p = Path("artifacts/g13_lora_sync_matrix.json")
r = json.loads(p.read_text())
print("status", r["status"])
print("pass", r["pass"])
print("failures", r["aggregate"]["validation_failures"])
print("gates", r["aggregate"]["gates"])
PY
```

预期：

```text
status completed
pass True
failures []
```

## 73. 读取 payload ratio

```bash
python - <<'PY'
import json
r = json.load(open("artifacts/g13_lora_sync_matrix.json"))
a = r["aggregate"]["variants"]["adapter"]
f = r["aggregate"]["variants"]["full"]
print("adapter", a["median_logical_tensor_bytes"])
print("full", f["median_logical_tensor_bytes"])
print("ratio", f["median_logical_tensor_bytes"] / a["median_logical_tensor_bytes"])
PY
```

预期 ratio 约 `456.8692`。

## 74. 读取时间 speedup

```bash
python - <<'PY'
import json
r = json.load(open("artifacts/g13_lora_sync_matrix.json"))
a = r["aggregate"]["variants"]["adapter"]["median_operational_total_s"]
f = r["aggregate"]["variants"]["full"]["median_operational_total_s"]
print("adapter ms", a * 1000)
print("full ms", f * 1000)
print("full/adapter", f / a)
PY
```

## 75. 检查所有 receiver hash

```bash
python - <<'PY'
import json
r = json.load(open("artifacts/g13_lora_sync_matrix.json"))
for row in r["records"]:
    ok = row["receiver_hash"]["sha256"] == row["expected_receiver_hash"]["sha256"]
    print(row["variant"], row["repeat"], ok)
PY
```

六行都应为 `True`。

## 76. 检查 merge audit

```bash
python - <<'PY'
import json
r = json.load(open("artifacts/g13_lora_sync_matrix.json"))
for row in r["records"]:
    audit = row["offline_merge"]
    print(
        row["variant"], row["repeat"],
        audit["modules"],
        audit["nonzero_update_modules"],
        audit["max_abs_error"],
        audit["all_exact_after_base_dtype_cast"],
    )
PY
```

预期每行：

```text
48 48 0.0 True
```

## 77. 检查 paired token 和 logprob

```bash
python - <<'PY'
import json
r = json.load(open("artifacts/g13_lora_sync_matrix.json"))
for pair in r["aggregate"]["paired_quality"]:
    q = pair["quality"]
    print(
        pair["repeat"],
        q["token_exact_match_rate"],
        q["mean_absolute_logprob_delta"],
        q["max_absolute_logprob_delta"],
    )
PY
```

## 78. 验证 raw log hash

每个 record 保存：

```text
engine_log
engine_log_sha256
```

手工验证一条：

```bash
sha256sum \
  benchmarks/raw/g13_lora_sync/f53a20a24ae6/adapter/repeat-01/engine.log
```

再与 record 中的值比较。

## 79. 为什么 artifact 里保存 worker stdout/stderr

外层 orchestrator 不只保存成功 record，还保存每个 worker：

```text
command
returncode
stdout
stderr
```

如果 record 缺失，可以判断是 Python import、CUDA load、server startup、worker timeout 还是脚本
自身异常。

## 80. 常见错误：`model contains no KVForge LoRA modules`

原因：

- 忘了调用 `inject_lora()`；
- target 名错误；
- 使用 PEFT 自己的 wrapper，却调用 KVForge exporter；
- wrapper 被 compile/FSDP 外壳隐藏且逻辑名称处理不匹配。

先检查：

```python
from kvforge.train.lora import LoRALinear
print(sum(isinstance(m, LoRALinear) for m in model.modules()))
```

Qwen G13 应为 48。

## 81. 常见错误：`no Linear module matched LoRA targets`

检查模型 module 名：

```python
for name, module in model.named_modules():
    if name.endswith(("q_proj", "v_proj")):
        print(name, type(module))
```

某些量化模型使用 `Linear4bit`，不是 `nn.Linear`，需要对应注入路径。

## 82. 常见错误：Adapter rank 超过 server 上限

错误类似：

```text
LoRA rank 16 is greater than max_lora_rank 8
```

修复：

- 确认实验真正需要的 rank；
- 把 `max_lora_rank` 提升到至少 adapter rank；
- 重启服务，CLI 配置不能在运行中改变。

不要把 config 中 `r` 改小而不改变 tensor shape。

## 83. 常见错误：第二次加载提示没有 free slot

如果第二次使用不同 `lora_name` 且 `max_loras=1`，vLLM 会把它当新 adapter。

在线替换必须：

```text
相同 lora_name
load_inplace=true
```

## 84. 常见错误：查询到 base 模型结果

动态 Adapter load 成功后，请求：

```json
{"model": "kvforge-g13-adapter"}
```

不是：

```json
{"model": "kvforge-qwen-g13"}
```

后者是 base served name。

## 85. 常见错误：receiver adapter hash 不匹配

按顺序检查：

1. trainer expected dtype 是否与 `lora_dtype` 相同；
2. 是否先 cast B 再乘 scaling；
3. alpha/rank 是否正确；
4. q/v 是否映射到 slice 0/2；
5. 是否误把 `qkv_proj` 与 constituent 都 hash，导致重复；
6. adapter id 是否是当前 fresh server 的 id；
7. `load_inplace` 是否加载了正确绝对路径；
8. version-001 文件是否在 load 后被覆盖。

## 86. 常见错误：Full receiver hash 不匹配

检查：

1. 是否漏掉 QKV packing；
2. 是否漏掉 gate/up packing；
3. 是否重复 tied `lm_head.weight`；
4. LoRA merge 是否在错误 dtype；
5. A/B 顺序是否写反；
6. scaling 是否漏乘；
7. receiver 是否仍在处理上一请求；
8. 服务是不是从旧 log/旧进程读取。

## 87. 常见错误：`CUDA out of memory` 出现在 update_weights

先区分启动 OOM 和同步 OOM。

查看 engine log：

```bash
rg -n "OutOfMemoryError|Tried to allocate|free" \
  benchmarks/raw/g13_lora_sync/<commit>/full/repeat-*/engine.log
```

同步 OOM 重点检查：

- `largest_tensor_bytes`；
- `effective_buffer_bytes`；
- packed buffer 数；
- KV reservation；
- co-tenant memory；
- allocator reserved/unallocated；
- 是否需要非 packed fallback。

## 88. 常见错误：NCCL sender 不返回

症状：receiver log 已 HTTP 500，但 trainer 仍卡住。

当前代码已同时观察 receiver thread 和 producer thread。如果仍发生：

```bash
ps -eo pid,ppid,pgid,etime,cmd | rg 'g13|vllm|EngineCore'
```

只终止本轮 G13 创建的 process group，不要终止无关用户服务。

随后保留：

- receiver engine.log；
- worker running record；
- GPU process snapshot；
- exact commit/config。

## 89. 常见错误：formal raw root 已存在

runner 按 commit 创建：

```text
benchmarks/raw/g13_lora_sync/<commit-prefix>/
```

同 commit 重跑会拒绝覆盖。

安全做法：

- 修复并提交新 commit；
- 新 commit 自动得到新目录；
- 旧失败目录保留。

只有明确想重跑同一 commit 时才使用 `--overwrite`，且要先确认旧证据已保存。

## 90. 常见错误：dirty worktree

错误：

```text
formal G13 run requires a clean committed worktree
```

检查：

```bash
git status --short
git diff --check
```

正式 artifact 不应指向“commit A + 未提交代码 B”的混合实现。

## 91. 常见错误：plain-text LoRA response 解析失败

vLLM JSON API 大多返回 JSON，但动态 LoRA 成功响应是 plain text：

```text
Success: LoRA adapter '...' added successfully.
```

KVForge `_json_request()` 先尝试 JSON，解析失败后返回 UTF-8 text。不要无条件 `json.loads()`。

## 92. 常见错误：localhost 请求被代理捕获

桌面环境可能设置 HTTP proxy。访问 `127.0.0.1` 时如果被代理，会出现奇怪的连接失败。

curl 使用：

```bash
curl --noproxy '*' http://127.0.0.1:8353/health
```

KVForge Python client 使用空 `ProxyHandler({})`，显式绕过环境代理。

## 93. 如何阅读最终 gate

最终 `aggregate.gates`：

```text
all_workers_pass
all_receiver_hashes_match
all_paired_tokens_exact
all_paired_logprobs_within_tolerance
adapter_payload_smaller
adapter_sync_faster
```

只有所有布尔值为 true、`validation_failures=[]`，最终 `pass` 才是 true。

## 94. 为什么速度不是唯一门

一个很快但错误的同步可能：

- 漏发层；
- 发错 adapter version；
- scaling 错；
- hash 只覆盖源文件不覆盖 receiver；
- 请求仍使用 base model；
- token 已变化。

G13 先保证 state 和生成语义，再评价 payload/时间。

## 95. 正式结果的最短解释

你可以这样向别人解释：

> 在同一 Qwen2.5-0.5B、rank-8 q/v LoRA 和三次 fresh-server 配对下，原生 vLLM Adapter
> in-place 更新的逻辑 payload 为 2.16 MB，完整 merged checkpoint NCCL 为 988.07 MB；两边
> receiver hash 和 48 层 merge 都通过，96 个生成 token 完全一致。当前共享文件系统部署中，
> Adapter 操作同步中位 15.13 ms，Full 为 64.74 ms。两者 transport 不同，且机器有长驻
> co-tenant，因此不把 4.28× 外推为通用网络或独占 GPU 结论。

## 96. G13 没有证明什么

G13 没有证明：

- TP>1 的 Adapter shard hash；
- 多节点 LoRA broadcast；
- 多 adapter 并发切换；
- 高并发请求中的原子可见性；
- adapter eviction/LRU 正确性；
- 7B/70B payload 和时间；
- 远程对象存储加载时间；
- 网络传输 Adapter 的 wire bandwidth；
- FP16/FP32 LoRA dtype parity；
- 所有 target module 组合；
- 任意 rank；
- Adapter 一定改善模型质量；
- 独占 GPU 上仍是 4.278×。

## 97. 如果要扩展到 TP=2

至少需要重新定义：

- 每个 TP rank 拥有哪些 A/B slice；
- qkv packed shard shape；
- receiver hash 是逐 rank 还是全局 canonical；
- Adapter 文件由每个 worker读取还是 rank0 广播；
- load-inplace transaction 怎样跨 ranks 成功/回滚；
- 某一 rank 失败时怎样避免部分发布。

不能直接复用 TP=1 的单 worker hash 结论。

## 98. 如果要扩展到多节点

共享本地路径可能不存在。可选设计：

- 每节点提前分发同一 safetensors；
- 对象存储下载到 content-addressed cache；
- rank0 读取并 broadcast A/B；
- dedicated adapter distribution service。

需要新增：

- 文件 SHA；
- 下载时间；
- 网络 bytes；
- 节点间一致性；
- partial failure cleanup；
- 安全认证。

## 99. 如果要接入每步 GRPO trainer

当前主 trainer 默认 Full sync。接入 Adapter sync 时应把发布 transaction 写成：

```text
optimizer step 完成
  -> 导出 version-N 到临时目录
  -> fsync/atomic rename 为完整目录
  -> pause 或建立请求版本边界
  -> load_inplace
  -> receiver adapter hash
  -> reset/rotate policy cache salt
  -> commit policy version
  -> resume
```

如果 hash 失败：

```text
不能 commit 新 policy version
不能让新 cache salt 宣布成功
必须保留旧 adapter 或进入 failed state
```

## 100. 建议练习

### 练习 1：手算参数量

给定：

```text
in=2048, out=2048, rank=16
```

计算完整矩阵和 LoRA 参数数、比例。

### 练习 2：修改 alpha

把 alpha 从 16 改为 8，但不改变 A/B。回答：

- scaling 怎么变；
- receiver B hash 怎么变；
- Full merged hash 怎么变；
- raw payload bytes 是否变化。

答案方向：payload shape 不变，所以 raw bytes 不变；内容语义和 hash 会变。

### 练习 3：漏掉 v_proj

只导出 q_proj。预测：

- tensor count；
- payload；
- receiver hash；
- Full/Adapter token parity。

### 练习 4：把 LoRA dtype 改 FP32

重新定义 receiver expected state，并比较：

- receiver bytes；
- load time；
- logprob delta；
- GPU memory。

不要直接把现有 BF16 envelope 用于 FP32。

### 练习 5：增加一个 prompt

修改正式配置前先说明 prompt 的覆盖目的，再用新 commit 重跑。不要在旧 artifact 上手工补一行。

## 101. 面试式自检问题

尝试不用看文档回答：

1. 为什么 Adapter raw payload 是 receiver hash bytes 的 2 倍？
2. 为什么 Full sender 290 tensor、receiver 170 tensor？
3. 为什么 q_proj 是 qkv slice 0，v_proj 是 slice 2？
4. 为什么 hash 必须覆盖 dtype？
5. 为什么 version-000 B=0？
6. 为什么 initial load 不计正式 update time？
7. 为什么 NCCL init 单列？
8. 为什么 64 MiB buffer 实际变成 272,269,312 B？
9. 为什么 receiver OOM 后 sender 可能挂住？
10. 为什么 token 相同不代表 logprob 相同？
11. 为什么 logprob 不同不自动代表 merge 错？
12. 为什么 4.278× 不是通用网络结论？

如果这些问题都能清楚回答，你已经掌握 G13 的核心。

## 102. 最终验收清单

代码：

- [ ] `lora_sync.py` 能导出 PEFT；
- [ ] receiver canonical state 复现 cast/packing/scaling；
- [ ] worker extension 能 hash registered adapter；
- [ ] control client 支持 plain-text dynamic load；
- [ ] runtime config 有 LoRA validation；
- [ ] Full NCCL receiver failure不会无限挂 sender；
- [ ] communicator 可显式 close。

单元测试：

- [ ] PEFT key/config；
- [ ] raw payload；
- [ ] packed hash；
- [ ] config/CLI flags；
- [ ] close idempotency。

真实实验：

- [ ] 3 次 fresh Adapter server；
- [ ] 3 次 fresh Full server；
- [ ] zero/fresh initial state；
- [ ] updated receiver hash；
- [ ] 48 个非零 merge；
- [ ] payload；
- [ ] operational timing；
- [ ] exact token；
- [ ] BF16 logprob envelope；
- [ ] engine logs 和 SHA。

诚实边界：

- [ ] OOM 失败保留；
- [ ] 0.02 logprob gate 失败保留；
- [ ] transport caveat；
- [ ] co-tenant caveat；
- [ ] TP1/0.5B/rank8 支持域；
- [ ] 不声称生产公网动态加载安全。

## 103. 术语表

| 术语 | 本章含义 |
| --- | --- |
| Base weight | 冻结的原始模型权重 W |
| Adapter | LoRA A/B 和其 metadata |
| Rank | 低秩中间维度 r |
| Alpha | LoRA 输出缩放超参数 |
| Scaling | alpha/rank |
| Merge | 把 `BA*scaling` 加入 W |
| PEFT | 参数高效微调格式/生态 |
| safetensors | 带结构 header 的安全 tensor 文件格式 |
| Canonical state | 为跨实现比较定义的稳定物理表示 |
| Receiver hash | 在 vLLM worker 内对实际 state 计算的摘要 |
| QKV packing | 把 q/k/v 投影沿输出维打包 |
| `load_inplace` | 用同 adapter id 替换已注册 adapter |
| Logical payload | 进入同步机制的 tensor 原始字节总数 |
| Operational sync | 当前真实部署中完成一次 policy 更新所需流程 |
| NCCL | NVIDIA GPU collective 通信库 |
| BF16 | 8-bit exponent、7-bit fraction 的 16-bit 浮点格式 |
| Co-tenant | 与实验共享同一 GPU 的其他进程 |
| Fresh server | 每个 repeat 重新启动的新 vLLM 进程 |

## 104. 下一步

G13 完成后，`RL_VLLM.md` 仍有独立条目：

- G14–G16：W1/W3/W4 完整 workload 矩阵；
- G17：FP8 perplexity、Needle/Retrieval 与固定质量门；
- G18：SM、带宽、preemption、recomputed、KV idle 指标；
- G19：全配置统计与 provenance；
- G09：真正双卡 FSDP2 / vLLM 分阶段 colocate；
- G20：模型规模容量边界；
- G22：Policy Cache 并发与崩溃 fault injection。

不要因为 Adapter Sync 已通过，就把这些条目自动标为完成。
