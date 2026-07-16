# 从零理解并验证 FP8 KV Cache 质量门

本章对应 `RL_VLLM.md` 的 G17。目标不是得到一句“FP8 更省显存”，而是建立一套生产上线前不能
绕过的质量门：固定生成、token/logprob、perplexity、数学 exact match、长上下文检索必须共同
通过。

如果你没有学习过浮点格式、语言模型概率或 perplexity，可以按顺序从第一节开始。

---

## 0. 学完后你应该能做到什么

1. 区分模型权重、activation 和 KV Cache；
2. 解释 BF16 与 FP8 的位宽差异；
3. 解释量化 scale 的作用；
4. 区分 FP8 default 与动态 KV scale；
5. 解释为什么显存节省不能证明质量安全；
6. 从 token logprob 推导 negative log likelihood；
7. 从 NLL 计算 perplexity；
8. 解释 exact match 与 logprob delta 各自捕捉什么；
9. 构造 2K/8K/16K 多 depth retrieval；
10. 解释为什么阈值必须在正式运行前声明；
11. 运行 G17 的三个 variant；
12. 读取 accepted candidate 与 failed candidate；
13. 不把 `G17 pass=true` 误读成所有 FP8 都通过；
14. 定位 PPL、logprob、retrieval 和动态 scale 失败；
15. 清楚说出当前证据的适用边界。

## 1. 固定目录和环境

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python - <<'PY'
import torch, vllm
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("vllm", vllm.__version__)
PY
```

正式证据使用 vLLM `0.25.1+cu129`。版本变化可能改变 FP8 kernel、scale 语义和质量，升级后应
重新跑门禁，不能沿用旧结论。

## 2. KV Cache 是什么

Transformer 自回归生成第 `t` 个 token 时，需要注意前面所有 token。每层 attention 会为历史
token 产生 Key 和 Value：

```text
K[layer, token, head, dim]
V[layer, token, head, dim]
```

若每生成一个 token 都重新计算全部历史 K/V，代价很大。KV Cache 把它们保存起来，后续 decode
直接读取。

KV 大致字节数：

```text
bytes ≈ tokens × layers × 2(K,V) × kv_heads × head_dim × bytes_per_element
```

因此把每元素从 2 bytes 的 BF16 降到 1 byte 的 FP8，理论上能显著增加 token 容量。

## 3. BF16 为什么不是“16 位整数”

BF16 是浮点格式：

```text
1 sign bit + 8 exponent bits + 7 fraction bits
```

它保留接近 FP32 的指数范围，但小数精度更低。FP8 只有 8 位，常见格式会在指数范围和尾数精度
之间取舍，因此更依赖 scale。

## 4. 量化 scale 的直觉

假设原值范围很小：

```text
[-0.03, 0.04]
```

直接映射到 FP8 可表示格点时，可能只用了很少范围。scale 把它放大后量化，读取时再缩回：

```text
q = fp8(x / scale)
x_approx = float(q) * scale
```

scale 太大：小值挤在少数格点，精度差；scale 太小：大值溢出或饱和。

## 5. 三个正式 Variant

配置：

```text
configs/serve/qwen_g17_kv_bf16.yaml
configs/serve/qwen_g17_kv_fp8_default.yaml
configs/serve/qwen_g17_kv_fp8_calibrated.yaml
```

含义：

- BF16：质量基线；
- FP8 default：vLLM 当前默认 KV scale 路径；
- FP8 calibrated：启动时启用 `--calculate-kv-scales` 的动态计算路径。

“calibrated”只是配置名称，不意味着它一定更准确。正式结果证明当前组合下它反而严重退化。

## 6. 为什么不能只比较生成文本

贪心生成时，两个候选 token 的概率可能非常接近。微小数值扰动足以改变第一个不同 token，后续
文本全部分叉。

反过来，生成文本完全相同也不代表分布相同；top-1 没变，但概率可能已大幅移动。

所以同时测：

```text
text exact match
token exact match
aligned generated-token logprob delta
teacher-forced corpus logprob delta
task accuracy
```

## 7. Logprob 是什么

模型对词表产生概率 `p(token | context)`。logprob：

```text
logprob = ln(p)
```

例如：

```text
p = 0.5 -> logprob ≈ -0.693
p = 0.1 -> logprob ≈ -2.303
```

概率越高，logprob 越接近 0。

比较 BF16 与 FP8 的同一个已对齐 token：

```text
delta = abs(logprob_fp8 - logprob_bf16)
```

本项目报告 mean 和 max；只看 mean 会隐藏少数极端 token。

## 8. Perplexity 从哪里来

对 corpus 中每个有效 next token：

```text
NLL = -mean(log p(target_token | previous_tokens))
PPL = exp(NLL)
```

直觉：PPL 越低，模型对真实下一个 token 越不“困惑”。

示例：平均 target logprob 为 `-2`：

```text
NLL = 2
PPL = exp(2) ≈ 7.39
```

PPL 只能在相同 tokenizer、相同 corpus、相同 mask/对齐规则下比较。

## 9. Teacher-Forced 为什么重要

自由生成一旦分叉，后续 token 不再可直接对齐。Teacher-forced 固定输入真实 token 序列，要求
模型在每个位置给真实下一个 token 打分：

```text
输入: t0,t1,t2,...
比较: p(t1|t0), p(t2|t0,t1), ...
```

这样 BF16 与 FP8 永远评价同一组 token，适合计算 PPL 和分布差。

## 10. 本项目的 PPL Corpus

文件：

```text
data/quality/perplexity_corpus.jsonl
```

查看：

```bash
sed -n '1,3p' data/quality/perplexity_corpus.jsonl
```

正式共 8 篇固定文档，得到 312 个有效 prompt logprob。小 corpus 适合确定性工程门禁，不代表
通用语言建模排行榜；若模型或目标领域变化，应增加领域 corpus。

## 11. 数学 Exact Match

固定 16 道数学 prompt，生成后做规范化并比较标准答案。它能发现“概率看似变化不大，但答案
正确性下降”的风险。

基线本身只有 0.500 exact match，因此门禁比较：

```text
candidate absolute drop relative to the same BF16 baseline
```

不能写成模型的通用数学能力只有或达到 50%；这里只是固定小型回归集。

## 12. 长上下文 Needle/Retrieval

正式组合：

```text
context lengths = [2048, 8192, 16384]
needle depths = [25%, 50%, 75%, 100%]
total = 12 cases
```

一个 case 的直觉：

```text
大量无关填充
  + 在指定深度插入唯一事实/编号
  + 末尾询问该事实
```

若 KV 精度损伤长距离注意力，深处 needle 的检索正确率可能下降。

## 13. 为什么 depth=100% 仍有意义

100% 表示 needle 接近上下文尾部边界，而不是一定完全在 query 后面。它检查插入边界、截断、
末端 tokenization 和最大长度计算，能发现 workload 生成器的 off-by-one。

## 14. 正式阈值

阈值在 `kvforge/benchmark/fp8_quality.py` 的 `QUALITY_THRESHOLDS` 中预声明，并写入 artifact：

```text
text exact match >= 0.50
token exact match >= 0.50
aligned mean logprob delta <= 0.50
aligned max logprob delta <= 3.00
PPL relative increase <= 10%
math exact absolute drop <= 12.5 percentage points
retrieval absolute drop <= 1/12
retrieval accuracy >= 75%
```

这些是当前小模型、本机回归套件的工程门槛，不是行业通用标准。

## 15. 为什么阈值必须先声明

若先看结果再设阈值，例如结果差 0.51 就把门改成 0.52，这叫 outcome-dependent gate。它只能
描述当前结果，不能阻止退化。

正式流程：

```text
代码固化阈值 -> clean commit -> 正式运行 -> 结果只负责 pass/fail
```

若以后业务要求改变阈值，应提交新理由和新 commit，并全部重跑。

## 16. 先检查质量实现

```bash
sed -n '1,320p' kvforge/benchmark/fp8_quality.py
```

重点找：

```text
run_perplexity_suite
run_fixed_seed_generation_suite
run_math_exact_suite
run_retrieval_suite
compare_fp8_quality
QUALITY_THRESHOLDS
```

理解数据流后再运行，比只看最终 `pass` 更能发现口径错误。

## 17. 运行单元测试

```bash
env -u LD_LIBRARY_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../.venv-vllm/bin/python -m pytest -q \
  tests/unit/test_formal_observability.py \
  tests/unit/test_workloads.py
```

单元测试不能替代真实 GPU FP8，但能先验证 retrieval case 数、统计和门禁逻辑。

## 18. 运行 G17

```bash
env -u LD_LIBRARY_PATH python scripts/run_g14_g19_matrix.py \
  --groups fp8 --repeats 3
```

它会依次启动三个独立配置。每个 variant 先 warmup，再运行三次固定套件。

成功完成覆盖门时：

```text
completed formal fp8: pass=True failures=[]
```

注意：这句话表示三个 variant 都被完整测量并正确分类，不表示三个 candidate 都通过质量门。

## 19. 正确读取 `pass` 语义

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g17_fp8_quality_gate.json").read_text())
print("implementation pass", d["pass"])
print("all quality outcomes pass", d["quality_outcomes_all_pass"])
print("accepted", d["accepted_candidate_repetitions"])
print("semantics", d["pass_semantics"])
PY
```

正式值：

```text
implementation pass = True
all quality outcomes pass = False
accepted = fp8_default repetitions 1,2,3
```

这是把“实验是否完整”与“候选是否可部署”分开。

## 20. 读取三类绝对指标

```bash
python - <<'PY'
import json
from pathlib import Path

d = json.loads(Path("artifacts/g17_fp8_quality_gate.json").read_text())
for row in d["records"]:
    q = row["suite"]
    print(
        row["variant"], row["repetition"],
        "ppl", q["perplexity"]["perplexity"],
        "math", q["math_generation"]["exact_match_accuracy"],
        "retrieval", q["retrieval"]["accuracy"],
    )
PY
```

若字段名随实现演进，先打印 `row.keys()` 和 `row["suite"].keys()`，不要凭记忆改 JSON。

## 21. 正式结果

| Variant | PPL | 数学 exact | Retrieval |
| --- | ---: | ---: | ---: |
| BF16 | 147.6849 | 0.5000 | 1.0000 |
| FP8 default | 157.5340 | 0.5000 | 1.0000 |
| FP8 dynamic | 2,212.5106 | 0.0625 | 0 |

三次重复完全一致。

## 22. 怎样判断 FP8 Default

相对 BF16：

```text
PPL relative increase = 6.669% <= 10%
text/token exact = 68.75% >= 50%
generated logprob mean/max = 0.160 / 2.003
teacher-forced logprob mean/max = 0.283 / 2.525
math drop = 0
retrieval drop = 0
```

所有门通过，所以当前模型、数据和运行时下可以接受。

## 23. 怎样判断 FP8 Dynamic

```text
text/token exact = 0
aligned generation prompts = 0
teacher-forced mean/max delta = 3.089 / 15.133
PPL relative increase = 1398%
math exact = 0.0625
retrieval = 0
```

没有任何自由生成 prompt 保持 token 对齐，因此 generation logprob mean/max 为 `null`。这不是把
缺失值当作通过；另有 exact-match 门已经失败，teacher-forced 对齐仍提供数值证据。

## 24. 为什么“动态计算 scale”反而可能更差

可能原因包括：

- scale 收集窗口与真实 token 分布不匹配；
- kernel 对当前硬件/模型的动态 scale 路径存在版本特定行为；
- scale 粒度与层/头/张量预期不一致；
- outlier 使 scale 过大，常见小值精度降低；
- 当前 vLLM 版本的功能虽可启动，但组合未达到生产质量。

本证据只证明“当前组合失败”，不凭结果猜定唯一根因。若要定位，需要逐层 KV 误差或上游 runtime
修复验证。

## 25. 常见失败：服务无法启动 FP8

检查：

1. GPU 是否支持相应 FP8 路径；
2. vLLM 版本；
3. `kv_cache_dtype` 拼写；
4. 模型 dtype 与 KV dtype 是否混淆；
5. engine log 是否显示 kernel/scale 错误。

```bash
find benchmarks/raw/g14_g19 -path '*g17*servers*' -type f -maxdepth 6 -print
```

不要在服务未启动时生成一个空质量 artifact 说“硬件不支持所以通过”。

## 26. 常见失败：Prompt Logprobs 全为空

检查配置是否启用 prompt token details，以及 API 请求是否要求 prompt logprobs。再确认首 token
通常没有 previous-token probability，统计时应 mask 掉无效位置。

## 27. 常见失败：PPL 大得离谱

按顺序检查：

1. log 是自然对数还是 log10；
2. 是否错误把 prompt 第一 token 纳入；
3. target 与预测位置是否错一位；
4. 是否把 padding 计入；
5. 是否对 sum 又做了一次 sum；
6. BF16 baseline 是否也异常；
7. token/text 是否来自相同 tokenizer。

先用极小序列手算：若两个有效 token logprob 是 `-1,-3`，NLL=2，PPL 应为 `exp(2)`。

## 28. 常见失败：自由生成不对齐

自由生成分叉是有效质量信号。处理规则：

- exact match 记失败；
- 只对仍完全对齐的 prompt 比 generation logprob；
- 记录 aligned prompt count；
- 仍用 teacher-forced corpus 比所有固定 target token；
- 不把未对齐 token 按位置强行相减。

## 29. 常见失败：Retrieval 结果总是 1

这可能是真通过，也可能是数据泄漏。检查：

- 答案是否在 query 中重复；
- distractor 是否意外包含答案；
- 插入深度是否真的变化；
- tokenizer 截断是否把大部分填充删掉；
- 请求 `max_model_len` 是否覆盖 16K；
- 输出 evaluator 是否只检查一个常见子串。

打印 12 个 case 的实际 token length、needle location 和 expected answer 做抽查。

## 30. 扩展到自己的模型

建议步骤：

1. 保留 BF16 基线；
2. 固定模型 snapshot 和 tokenizer；
3. 用业务 corpus 替换或扩充 8 篇文本；
4. 加入业务任务 exact/semantic evaluator；
5. 将 retrieval context 扩到目标最大长度；
6. 在看到结果前声明阈值；
7. 至少三次独立服务运行；
8. 分开记录“实验完整”和“候选通过”；
9. 保存 failed candidate；
10. 模型/runtime/硬件升级后全部重跑。

## 31. 实验记录模板

```text
日期：
Git commit：
模型 snapshot/tokenizer：
GPU：
vLLM/CUDA：
BF16 配置：
候选配置：
KV dtype/scale 模式：
seed/sampling：
PPL corpus hash/文档数/有效 token：
生成 prompt 数：
数学题数：
retrieval 长度/depth：
预声明阈值：
BF16 指标：
候选指标：
每个 gate：
accepted：
failed：
raw/artifact：
可以证明：
不能证明：
```

## 32. 小练习

1. 若平均 logprob 从 `-4.0` 变成 `-4.1`，PPL 相对增加多少？
2. 为什么 text exact 低但 task exact 仍可能相同？
3. 为什么没有 aligned generation prompt 时不能把 logprob delta 记 0？
4. 找到一个 16K、75% depth retrieval case，确认实际 token 长度和 needle 位置。
5. 从 artifact 列出 FP8 default 三次所有 gate。
6. 解释为什么 G17 `pass=true` 与 `quality_outcomes_all_pass=false` 可以同时成立。

## 33. 本章验收问题

- FP8 KV 影响的是权重还是缓存？
- scale 太大和太小分别有什么风险？
- PPL 为什么必须用同一 corpus/tokenizer？
- 自由生成与 teacher-forced 各解决什么问题？
- 为什么长检索要覆盖多个 depth？
- 动态 scale 失败后，正确的默认动作是什么？
- 当前 FP8 default 通过能否证明 70B 也安全？为什么？

## 34. 对应代码、测试和证据

实现：

- `kvforge/benchmark/fp8_quality.py`
- `scripts/run_g14_g19_matrix.py`
- `data/quality/perplexity_corpus.jsonl`
- `configs/serve/qwen_g17_kv_bf16.yaml`
- `configs/serve/qwen_g17_kv_fp8_default.yaml`
- `configs/serve/qwen_g17_kv_fp8_calibrated.yaml`

测试：

- `tests/unit/test_formal_observability.py`
- `tests/unit/test_workloads.py`

证据：

- `artifacts/g17_fp8_quality_gate.json`
- `benchmarks/raw/g14_g19/47f83185d701/g17/`
- `reports/g14_g19_formal_workloads_quality_observability_report.md`

下一章会解释如何在真实压力下观测 GPU、KV、抢占、重算和淘汰，并把所有正式结果绑定到可复现
的方法学 manifest。
