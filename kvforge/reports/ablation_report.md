# KVForge E1–E8 最终消融报告

生成日期：2026-07-15

正式 M5 实现 commit：`308c0d4d32a907bc33c3efdfbbe4f5d60469b39e`

## 1. 消融矩阵完成状态

| 组 | Baseline | Variant | 正式结论 |
| --- | --- | --- | --- |
| E1 | Transformers | vLLM concurrent rollout | vLLM 4.30× mean token/s |
| E2 | Single | TP2 / DP2 | 小模型 PCIe 主机上 DP2 最快 |
| E3 | Prefix Off | On, 128–2,048 prefix | 并发 8、2K prefix TTFT 改善 58.9% |
| E4 | Round-Robin | Least-Queue / Prefix-Affinity | Affinity +5.47pp hit，但出现 2:1 热点 |
| E5 | BF16 KV | FP8 default / dynamic scale | 容量 +100%；dynamic quality 不通过 |
| E6 | Chunked Off | 2K/4K/8K/16K budget | 同质 prefill 下 2K TTFT 更差 24.5% |
| E7 | Split | Colocate Sleep / No-Sleep | Split 更快；Sleep 用 81.8 ms 多换 12,056 MiB |
| E8 | Restart/Reload | NCCL/IPC + versioned cache | Live sync 比 restart 快 279.5× / 13.0× |

所有主组都有真实运行 artifact。本报告冻结于 M5 E1–E8；后续 E9、E10、E11、E12 已分别在
G10、G11、G08、G12 的独立报告中完成，E13 仍是扩展待办，不反写或混入这份历史主矩阵。

## 2. 最终九个问题

### 2.1 模型在哪些情况下适合 TP2，哪些适合 DP2？

当前 0.5B 模型单卡可放，DP2 在 concurrency 1/8/32 都比 TP2 高 38%/40%/35% output
throughput；concurrency 32 时 DP2 还具有更低 ITL。原因是本机两卡为 PHB/PCIe、无 NVLink，
TP 每层通信成本不能被小模型计算隐藏。

决策：单卡能容纳完整 weights + 目标 KV 时优先 DP2；只有单卡容量不足、或单请求必须跨卡
才能获得所需 context/KV 容量时选择 TP2。没有实际跑过的大模型规模不写成性能结论。

### 2.2 Prefix Cache 在多长公共前缀、多少并发下开始有效？

concurrency 8 时，128 tokens 已得到 43.75% hit 和 17.3% p95 TTFT 改善；512 tokens 为
18.2%，1K 为 28.1%，2K 为 58.9%。因此当前请求/模型上“开始有效”约 128 tokens，而
“足以显著改变容量规划”在 1K–2K。concurrency 1 的绝对 prefill 很短，未稳定获得同等收益。

### 2.3 Prefix-Affinity 是否造成热点和尾延迟问题？

会造成热点：Replica 从 24/24 变为 32/16。Cache hit 由 76.56% 提升到 82.03%；p95 TTFT
68.14 ms，比 Round-Robin 的 70.80 好，但比 Least-Queue 的 66.07 差 3.1%。所以本轮热点
尚未让 tail 恶化到 Round-Robin 以上，却已经吞掉一部分 cache 收益；需要保留 queue penalty。

### 2.4 FP8 KV 实际增加多少可服务 Token？

相同 22.36 GiB budget：1,953,856 → 3,907,728，精确 +100%。Default FP8 保持 50% exact
answer rate，但只有 68.75% 文本与 BF16 完全一致；dynamic scale 仅 6.25% exact，质量 gate
失败。容量翻倍不能自动转化为“可安全服务 token”翻倍，需先通过任务质量门槛。

### 2.5 Chunked Prefill 如何改变 TTFT 和 ITL？

32K、concurrency 2：Off 为 489.85/13.24 ms p95 TTFT/ITL；2K 为 609.68/13.54 ms；8K 为
500.30/12.52 ms；16K 为 489.51/13.00 ms。小 budget 增加 TTFT，8K 在这轮略改善 ITL。
结论是 token budget 调节 prefill 切片与 decode 响应之间的权衡，不存在单一最佳值。

### 2.6 Colocate 与 Split 哪个阶段利用率更高？

没有用不完整 NVML 样本编造“GPU utilization 百分比”。可直接回答的阶段指标是：Split
rollout 333.33 token/s、NCCL 44.77 ms；Colocate Sleep rollout 165.90 token/s、IPC
960.00 ms。因此当前小模型的 rollout/sync 阶段 Split 明显更高效。Colocate 的优势体现在
释放显存和让较大 workload 可运行，而不是这轮速度。

### 2.7 NCCL/IPC Weight Sync 相比 Reload 节约多少时间？

Restart to health 12.514 s。NCCL 44.77 ms，节约 99.64%（279.53×）；IPC 960.00 ms，节约
92.33%（13.04×）。Restart to first result 为 12.684 s，若把冷首请求也计入，差距更大。

### 2.8 Sleep Mode 节省多少显存、增加多少成本？

Level 2 从 ready 12,863 MiB 降到 807 MiB，释放 12,056 MiB；weights-only 为 1,827 MiB。
sleep + partial weights wake + KV wake 为 82.97 ms；完整生命周期 119.03 ms，相比 No-Sleep
37.24 ms 多 81.79 ms。是否值得由 OOM 风险决定，不由小模型速度决定。

### 2.9 Policy-Versioned Cache 是否完全消除旧权重 KV 误复用？

在测试范围内是：5 次 update 的 receiver hash 全匹配；Split 的 4 个新 salts 全不同且 reset
4 次；M2 的新 salt cold/hot 和显式 reset cold 均通过；checkpoint resume 也恢复正确 version。
事务实现现为 preview 后、receiver hash/reset 成功才 commit。

科学边界：有限的 5 次更新不能证明所有并发/crash schedule。更强的“完全”结论需要长期
stress、in-flight fault injection 和 crash consistency model；报告不把当前通过外推为形式化证明。

## 3. 统一数据的读取方式

`benchmarks/results.parquet` 每行是一组 experiment run 或 lifecycle measurement，包含
`experiment_id`、`variant`、commit、source artifact 与可用指标。示例：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
../.venv-vllm/bin/python - <<'PY'
import pyarrow.parquet as pq
t = pq.read_table('benchmarks/results.parquet')
print(t.to_pandas().groupby(['experiment_id', 'variant']).size())
PY
```

`benchmarks/raw_requests.jsonl` 有 1,424 行：E2 288、E3 512、E4 144、E5 192、E6 180、
E7 rollout 48、W5 60。每行带 `record_type`、experiment/variant 和 source path，可以回到原
JSONL，而不是从图表反推数据。

## 4. 可复现性与不采用的结论

- 没有宣称 GRPO reward 单调或收敛；step 4 明确回落。
- 没有宣称 FP8 dynamic scale 可用；正式质量结果明确不通过。
- 没有宣称 Prefix-Affinity 无热点；32/16 已量化。
- 没有宣称 Chunked Prefill 必然加速；2K budget 在当前 workload 更慢。
- 没有宣称 IPC 普遍慢于 NCCL；这里只比较当前 vLLM HTTP IPC 与本机 NCCL 实现。
- 没有把 0.5B 结果外推成 70B 实测。
