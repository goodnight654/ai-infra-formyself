# 第 13 章：用 TRL 给 GRPO Loss 做独立数值对照

这一章解决一个很容易被忽略的问题：一段 GRPO 代码“看起来符合公式”，不等于它与实际使用的
参考实现语义一致。mask 如何归一化、KL 的方向、clipping 发生在哪一级，任何一个细节不同都
可能让训练目标发生变化。

对应验收项：G21。正式 evidence 是 `artifacts/g21_trl_grpo_reference.json`。

## 1. 本章目标

学完后你应该能：

1. 解释 current、old、reference policy log-prob 各自的作用；
2. 手算一个最小 clipped policy objective；
3. 理解为什么只比较 loss 不够，还要比较梯度；
4. 区分“直接运行 TRL 源码”和“复制一份 TRL 公式”；
5. 读取版本、源码路径和源码 SHA-256 provenance；
6. 修改 shape、mask、`beta` 后重新运行对照；
7. 正确描述对照证明了什么，以及没有证明什么。

## 2. 先从 PPO/GRPO 的三个 policy 快照说起

对一个 completion token，记：

- `current_log_prob`：正在优化的当前 policy 给这个 token 的 log probability；
- `old_log_prob`：生成 rollout 时旧 policy 的 log probability；
- `reference_log_prob`：固定 reference model 的 log probability，用于 KL 约束。

current 与 old 的概率比为：

```text
ratio = exp(current_log_prob - old_log_prob)
```

如果 advantage 为正，希望提高这个 completion 的概率；为负则希望降低。但 ratio 变化太大可能
使离线 rollout 被过度利用，所以使用 `clip_epsilon` 把 ratio 限制在邻域内，再取 unclipped 和
clipped objective 中更保守的一项。

KVForge 的 token loss 可写成：

```text
policy_objective = min(ratio * advantage, clipped_ratio * advantage)
token_loss = -(policy_objective - beta * KL)
```

completion 可能有 padding，因此只让 `completion_mask == 1` 的 token 进入序列均值，再对 batch
取均值。

## 3. 一个可以手算的例子

假设一个 completion 只有两个有效 token：

```text
current log-prob = [-0.5, -1.0]
old log-prob     = [-0.6, -0.9]
advantage        =  0.8
clip epsilon     =  0.2
```

第一个 ratio 是 `exp(0.1) ≈ 1.1052`，在 `[0.8, 1.2]` 内；第二个是
`exp(-0.1) ≈ 0.9048`，也在范围内。因此这两个 token 此时不会触发 clipping。如果 current-old
变成 0.5，ratio 约 1.6487，就会被 clipped branch 限制。

当 `beta > 0` 时还会增加 reference KL penalty。KVForge 与当前 TRL 受测配置使用同一
non-negative reverse-KL estimator。你不需要靠名称猜方向，数值对照会直接检查最终 loss 和
对 current log-prob 的梯度。

## 4. 为什么比较梯度比只比较标量 loss 更强

不同实现有可能在一个随机 batch 上偶然得到相同均值 loss，但 token 间贡献不同。optimizer 真正
使用的是梯度，所以 G21 比较两项：

```text
absolute_loss_error
max_absolute_gradient_error
```

对照使用 float64，减少低精度舍入噪声；门槛为 `1e-12`。三组正式 case 的两个误差都严格为
0。float64 只用于小 tensor 数值参考，不代表正式大模型训练要改成 float64。

## 5. “直接调用 TRL”是怎样实现的

打开适配器：

```bash
sed -n '1,260p' kvforge/rl/trl_reference.py
```

它做了以下几件事：

1. 导入已安装的 `trl.trainer.grpo_trainer.GRPOTrainer`；
2. 构造一个最小 trainer shell，固定 `loss_type=grpo`、token-level importance sampling 和
   gradient accumulation=1；
3. 只替换模型 forward 到 log-prob 的部分，让它返回调用者提供的 `current_log_probs`；
4. ratio、clipping、KL、mask、normalization 和 autograd 全部继续执行安装包中的
   `GRPOTrainer._compute_loss`；
5. 用 `inspect.getsourcefile` 找到实际执行的 TRL 源码，并计算文件 SHA-256。

这和复制参考公式有本质区别。若复制公式，两份代码可能犯同一个错误，或者参考库升级后副本仍
悄悄停留在旧语义。直接执行安装包能够检测这种漂移。

## 6. 安装并确认 reference 环境

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
python -m pip install -e '.[trl-reference]'
```

确认版本和源文件：

```bash
python - <<'PY'
import inspect
import trl
from trl.trainer.grpo_trainer import GRPOTrainer
print("trl_version", trl.__version__)
print("grpo_source", inspect.getsourcefile(GRPOTrainer))
PY
```

正式 artifact 绑定 TRL 1.8.0 和 source SHA-256
`52d9a6c1e298df35d0da4a6fa17874d750ee627f6ac15393c8860d74d1ba4917`。若本机输出不同，应该重新
运行 G21，而不是手工把旧 artifact 的版本改掉。

## 7. 运行正式对照

```bash
python scripts/run_trl_grpo_reference.py
```

脚本固定运行三组 case：

| seed | shape | beta | 覆盖目的 |
| ---: | ---: | ---: | --- |
| 17 | 4×5 | 0.00 | 无 reference KL 的纯 clipped objective |
| 23 | 8×7 | 0.04 | 常见小 KL 系数和更大 batch |
| 31 | 3×11 | 0.10 | 更长 token 轴与更强 KL |

每组随机生成不同 completion length，所以 mask 中同时存在有效 token 和 padding。脚本依次：

1. 用 KVForge `grpo_loss` 计算标量 loss；
2. 对 current log-prob 求梯度；
3. 用 TRL adapter 对完全相同 tensor 计算 loss；
4. 对同一个 current tensor 求参考梯度；
5. 写入每组误差及总体最大误差。

## 8. 读懂 artifact

先做布尔验收：

```bash
jq -e '.pass == true' artifacts/g21_trl_grpo_reference.json
```

再读 provenance：

```bash
jq '{implementation_commit, reference, dtype, clip_epsilon,
     tolerance, max_absolute_loss_error,
     max_absolute_gradient_error, pass}' \
  artifacts/g21_trl_grpo_reference.json
```

最后逐 case 查看：

```bash
jq '.cases[] | {seed, batch, tokens, beta, active_tokens,
    kvforge_loss, trl_loss, absolute_loss_error,
    max_absolute_gradient_error}' \
  artifacts/g21_trl_grpo_reference.json
```

正式结果应满足：

- dtype 为 `float64`；
- 三组 `active_tokens` 分别小于或等于 batch×tokens，说明 mask 真在工作；
- 最大 loss 误差为 0；
- 最大 gradient 误差为 0；
- `pass` 为 true。

## 9. 怎样添加一个新 case

打开 `scripts/run_trl_grpo_reference.py`，在 `cases` 中增加：

```python
{"seed": 41, "batch": 6, "tokens": 9, "beta": 0.2},
```

然后重新运行脚本。新增 case 应覆盖新的 shape 或语义角落，不要只是换 seed 堆数量。值得增加的
边界包括：

- 所有 completion 恰好一个有效 token；
- ratio 大量落在 clip 区间外；
- advantage 同时有正、负和接近零；
- 更大 `beta`；
- mask 极度稀疏。

若要形成新的正式 artifact，必须同时提交修改后的 case 定义、结果 JSON、测试和报告解释。

## 10. 输入校验实验

适配器会在进入 TRL 前验证 shape。可以在临时 Python 中观察错误：

```bash
python - <<'PY'
import torch
from kvforge.rl.trl_reference import trl_grpo_loss

current = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)
old = torch.zeros((2, 4), dtype=torch.float64)
advantages = torch.ones(2, dtype=torch.float64)
mask = torch.ones((2, 3), dtype=torch.float64)

try:
    trl_grpo_loss(current, old, advantages, mask)
except ValueError as error:
    print(type(error).__name__, str(error))
PY
```

预期：`current and old log probabilities must have equal shape`。清晰的早期错误比让广播规则产生
貌似可运行的错误 loss 更安全。

## 11. G21 证明了什么、没有证明什么

它证明在 artifact 锁定的 TRL 版本、配置和三组 shape 下：

- KVForge 与 TRL 的 clipped loss 标量一致；
- 对 current log-prob 的梯度一致；
- completion mask 和 `beta=0/非零` 受测语义一致。

它没有证明：

- 两边 tokenizer 或模型 forward 一致；
- rollout sampling 一致；
- reward plugin、group advantage normalization 或数据管道一致；
- optimizer、gradient accumulation、多 rank reduction 一致；
- 所有 TRL 配置项和未来版本都一致。

因此报告用词应是“受测 GRPO loss 与 TRL 数值对齐”，不能写成“KVForge 完全等价于 TRL”。

## 12. 常见失败

### 12.1 `No module named 'trl'`

安装可选依赖：

```bash
python -m pip install -e '.[trl-reference]'
```

随后用同一个 `python` 检查 `import trl`。不要一边用系统 pip 安装，一边用另一个 venv 的
Python 运行。

### 12.2 直接运行脚本找不到 `kvforge`

历史首次直接运行时，Python 把 `scripts/` 放在 import path 首位而没有项目根目录，报
`No module named 'kvforge'`。当前脚本会先插入仓库根目录。失败 artifact 为
`artifacts/g21_direct_script_import_failure.json`，它发生在 reference 执行前，没有污染正式
数值结果。

### 12.3 TRL 升级后属性不存在

`GRPOTrainer` 是外部库，内部属性会变化。先记录新版本和 source path，再查看 traceback 对应的
首个缺失属性。应更新 adapter 以匹配新版本公开/实际语义，并重新跑所有 case；不要用
`try/except: pass` 跳过属性后继续沿用旧通过结果。

### 12.4 loss 一致但 gradient 不一致

优先检查是否有 `.detach()`、in-place 操作、mask dtype 转换或不同 normalization denominator。
保留失败 tensor 的 seed、shape 和 beta，使问题可以最小复现。不能只把 gradient tolerance 放宽。

## 13. 实验记录模板

```text
日期：
git commit：
Python/PyTorch 版本：
TRL 版本：
TRL source path：
TRL source SHA-256：
loss type：
importance sampling level：
clip epsilon：
beta 列表：
shape 列表：
dtype：
tolerance：
max loss error：
max gradient error：
失败 case：
artifact：
不能外推的边界：
```

## 14. 自测题

1. 为什么 current 与 old log-prob 必须分开？
2. completion mask 如果只在最终 loss 后相乘，可能产生什么 normalization 错误？
3. 为什么 source SHA-256 比只记录 `trl.__version__` 更强？
4. loss 为 0 误差但 gradient 不同，可以判通过吗？
5. 为什么 G21 不能证明 rollout 或 reward 系统与 TRL 一致？

最后，在不查看代码的情况下从 artifact 找出：参考 TRL 版本、源码 hash、三组 beta、最大 loss
误差、最大梯度误差及 tolerance。能够解释每个字段存在的理由，才算完成本章。
