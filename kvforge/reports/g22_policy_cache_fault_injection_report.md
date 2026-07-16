# G22 Policy Cache 并发与崩溃故障注入报告

## 1. 结论

G22 已在实现提交 `1a507bee4358cedd9981d2348d7ee206a9443f73` 上完成三轮正式验证。
权威聚合结果是
[`artifacts/g22_policy_cache_fault_injection.json`](../artifacts/g22_policy_cache_fault_injection.json)，
请求级和进程级原始记录位于
[`benchmarks/raw/g22_policy_cache/1a507bee4358/`](../benchmarks/raw/g22_policy_cache/1a507bee4358/)。

三轮结果全部通过：

| 验收面 | 每轮配置 | 三轮聚合 | 结果 |
| --- | ---: | ---: | --- |
| reader 线性化 | 4 个读进程、64 次提交 | 1,565 次读取、192 次提交 | 通过 |
| 并发 writer CAS | 8 个写进程争抢同一 successor | 3 个 winner、21 个 conflict | 通过 |
| 硬崩溃恢复 | 3 个持久化阶段 | 9 次 `os._exit(91)` | 通过 |
| receiver hash mismatch | 1 次/轮 | 3 次全部拒绝 | 通过 |
| in-flight abort | 32 个活跃任务/轮 | 96 个全部取消 | 通过 |

因此，G22 要求的四项证据均已得到覆盖：

1. in-flight abort：更新窗口关闭新请求，并取消已经登记的活跃请求；
2. reader 线性化：每次读取都对应某个完整提交状态，版本不回退、不读取撕裂 JSON；
3. hash mismatch：物理接收端 hash 与候选 hash 不一致时，逻辑版本和状态文件字节均不变化；
4. crash recovery：在临时文件 fsync、原子替换和目录 fsync 后分别硬退出，恢复后只看到完整旧状态或完整新状态。

## 2. 为什么原实现还不足以完成 G22

G22 之前的 `PolicyVersionManager` 已经使用临时文件加 `os.replace`，可以满足一个进程内的基础
原子替换，但尚不能证明多进程和故障场景：

- 每个进程缓存自己的 `_state`，两个 writer 可以同时预览同一个下一版本；
- 没有跨进程锁，无法在持久状态上执行 compare-and-swap；
- reader 没有显式 refresh 和共享锁语义；
- 临时文件没有显式 file fsync 和 parent-directory fsync；
- 崩溃残留临时文件没有恢复清理入口；
- Router 只根据 queue depth 拒绝更新，没有 drain/abort 协调器；
- 逻辑 policy commit 没有独立接收 `receiver_weight_hash` 作为发布门禁。

这意味着“正常路径通过”不能自动推出“并发、取消和崩溃路径正确”。G22 专门补齐这些空白。

## 3. 最终事务不变量

一次策略/缓存更新现在遵守如下顺序：

```text
close request admission
        ↓
reject / drain / abort registered in-flight tasks
        ↓
active request count == 0
        ↓
reset prefix cache when requested
        ↓
preview next PolicyState
        ↓
verify receiver_weight_hash == candidate.weight_hash
        ↓
exclusive file lock + durable-state CAS
        ↓
fsync(temp) → os.replace → fsync(parent directory)
        ↓
publish new policy_version/cache_salt
        ↓
reopen request admission
```

任一步抛出异常，请求入口都会在 `finally` 中重新开启。hash 校验发生在持久化之前，所以错误
权重不会获得新的逻辑版本。writer CAS 发生在独占锁内，所以同一个 durable version 最多只有一个
直接 successor。

## 4. 实现变化

### 4.1 跨进程 reader/writer 锁

[`kvforge/kv/policy_version.py`](../kvforge/kv/policy_version.py) 为状态文件建立同目录 sibling
lock file。reader 使用 `LOCK_SH`，writer 使用 `LOCK_EX`。

reader 的线性化点是在共享锁内完成完整 JSON 读取和 `PolicyState` 校验的时刻。writer 的发布
线性化点是独占锁内的 `os.replace`。所有 KVForge writer 都必须经过这一协议。

### 4.2 持久状态 CAS

`preview()` 先刷新当前 durable state。`commit()` 获取独占锁后再次读取 durable state，并检查：

```text
candidate.policy_version == durable.policy_version + 1
candidate.last_sync_step >= durable.last_sync_step
candidate.cache_salt == salt(candidate.version, candidate.weight_hash)
```

如果另一个进程已经提交，落后的候选会收到 `PolicyConflictError`，不会覆盖 winner。

### 4.3 fsync 与崩溃恢复

一次持久化包含三个可观测阶段：

1. 把完整 JSON 写入唯一临时文件，flush 并 `fsync(temp)`；
2. `os.replace(temp, primary)` 原子切换名字；
3. `fsync(parent_directory)` 持久化目录项变化。

唯一临时文件包含 PID 和 UUID，多个 writer 不会共享同一个 `.tmp` 名字。启动和显式 `recover()`
会在验证 primary state 后清理遗留临时文件。

### 4.4 receiver hash 发布门

`commit(candidate, observed_weight_hash=...)` 在获取写锁前比较：

```text
observed_weight_hash == candidate.weight_hash
```

不相等时抛出 `WeightHashMismatchError`。GRPO trainer 的真实接收端 readback hash 已接入该参数；
Router API 也支持独立的 `receiver_weight_hash` 字段。

如果调用方省略 Router API 的 `receiver_weight_hash`，服务会为兼容旧的控制面调用使用声明的
`weight_hash`。因此，只有调用方提供了独立 readback hash 时，才能把该次 API 更新称为“物理
receiver hash 已验证”。正式 mismatch fault injection 明确提供了两份不同值。

### 4.5 in-flight request gate

[`kvforge/kv/policy_transaction.py`](../kvforge/kv/policy_transaction.py) 实现三个模式：

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `reject` | 只要还有活跃请求就拒绝更新 | 默认保守控制面 |
| `drain` | 停止接收新请求，等待旧请求自然结束 | 不希望中断用户请求 |
| `abort` | 停止接收新请求，取消全部已登记任务 | 在线 RL 快速切换 |

Router proxy 在选择 replica 之前登记当前 asyncio task，在所有成功、失败和取消路径的 `finally`
中注销，并同步完成 replica queue accounting。更新端通过单独的 policy-update lock 串行化多个更新。

## 5. 正式实验方法

正式命令：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH python scripts/run_g22_policy_cache_stress.py --repeats 3
```

runner 在写任何正式结果前检查 Git：

```text
branch = codex/kvforge-rl-vllm
commit = 1a507bee4358cedd9981d2348d7ee206a9443f73
dirty = false
```

进程启动方法固定为 `spawn`，避免测试依赖 fork 后继承的 Python 对象状态。

### 5.1 reader 线性化

每轮创建：

- 1 个 writer；
- 4 个独立 reader process；
- 64 个正常 successor commit；
- 每个 reader 约每 0.5 ms 执行一次 `refresh()`。

runner 保存 0–64 的全部 committed state，并逐条验证 reader 记录：

- 版本序列单调不减；
- 最终观察到 64；
- 每个完整状态都精确等于相同版本的某个 committed state；
- 不允许字段混合，例如 version 来自新状态而 hash 来自旧状态。

### 5.2 writer 竞争

每轮 8 个独立进程先从 version 0 构造 version 1，然后通过 multiprocessing barrier 同时进入
`commit()`。

验收条件：

- 正好 1 个 `committed`；
- 正好 7 个 `PolicyConflictError`；
- durable state 等于 winner state；
- 8 个进程均正常处理结果并以 0 退出。

### 5.3 crash recovery

每个崩溃点在单独的状态目录中运行。fault callback 不抛普通异常，而是直接调用
`os._exit(91)`，因此 Python 的 `finally`、对象析构和临时文件清理都不会执行。

| 崩溃点 | replace 是否发生 | 预期恢复版本 |
| --- | --- | ---: |
| `after_temp_fsync` | 否 | 0，保留完整旧 primary |
| `after_replace` | 是 | 1，读取完整新 primary |
| `after_directory_fsync` | 是且目录已 fsync | 1，读取完整新 primary |

第一种情况预期出现一个 orphan temp；恢复构造器验证旧 primary 后将其删除。后两种情况下临时
文件已经被 rename，不应出现 orphan。

### 5.4 hash mismatch

候选使用 `expected-receiver-hash`，观察值故意设为 `corrupted-receiver-hash`。runner 同时比较：

- 异常类型；
- 前后 `PolicyState`；
- 前后状态文件 SHA-256；
- 前后 policy version。

只有四项全部不变才通过。

### 5.5 in-flight abort

每轮先用一个任务验证 `reject` 不会误取消原任务。随后创建 32 个已经登记且无限等待的请求任务，
再执行 `abort`。

验收条件：

- abort 前 active=32，之后 active=0；
- 32 个 task 全部收到 `CancelledError`；
- commit 窗口内新登记被拒绝；
- 32 个请求观察到的都是 version 0 和旧 salt；
- 清空后才发布 version 1 和新 salt；
- resume 后 accepting=true、active=0。

## 6. 正式结果

### 6.1 每轮摘要

| Repeat | reader observations | reader/write elapsed | writer winner/conflict | abort 数 | abort elapsed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 524 | 0.444485 s | 1 / 7 | 32 | 0.000153 s |
| 2 | 522 | 0.451714 s | 1 / 7 | 32 | 0.000277 s |
| 3 | 519 | 0.462792 s | 1 / 7 | 32 | 0.000119 s |

三个 reader 试验共 1,565 个观察。reader 可以跳过中间版本，因为它不需要对每个 commit 都读取
一次；线性化要求的是每次实际读取必须对应一个完整合法状态，且同一 reader 的观察不能回退。

### 6.2 writer CAS

三轮均为 8 个 contender 中 1 个成功、7 个冲突。winner 的编号可以不同，这是调度器竞争的正常
结果；正确性门槛不依赖指定进程获胜，只要求 durable history 中同一版本只有一个 winner。

### 6.3 崩溃矩阵

9 个子进程均以预声明的 91 退出：

| 阶段 | 次数 | 恢复版本 | orphan before | orphan after |
| --- | ---: | ---: | ---: | ---: |
| after temp fsync | 3 | 0 | 每轮 1 | 0 |
| after replace | 3 | 1 | 0 | 0 |
| after directory fsync | 3 | 1 | 0 | 0 |

没有 case 产生不可解析 primary，也没有观察到字段级混合。

### 6.4 hash mismatch

三轮均抛出 `WeightHashMismatchError`，状态文件前后 SHA-256 完全相同，version 保持 0。候选
version 1 从未成为可见状态。

### 6.5 in-flight abort

三轮共取消 96 个任务，遗漏为 0。abort 协调本身的平均耗时为 0.000183 s，population standard
deviation 为 0.000068 s，95% CI half width 为 0.000077 s。

这个耗时只表示当前 Python asyncio 等待任务的故障注入场景，不代表真实 HTTP/vLLM 请求取消
延迟，也不作为 Serving 性能结论。

## 7. 原始证据追溯

每轮 artifact 保存 26 个 raw 文件的相对路径、字节数和 SHA-256。主要入口：

```text
repeat-N/
├── reader-linearization/
│   ├── committed-states.json
│   ├── reader-0.jsonl ... reader-3.jsonl
│   └── policy.json
├── writer-contention/
│   ├── writer-0.json ... writer-7.json
│   └── policy.json
├── crash-recovery/
│   ├── after_temp_fsync/case.json
│   ├── after_replace/case.json
│   └── after_directory_fsync/case.json
├── hash-mismatch/case.json
├── inflight-abort/case.json
└── repeat-result.json
```

正确性测试：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/correctness/test_g22_artifact.py
```

测试会重新计算全部 78 个 raw 文件的 SHA-256，并独立重放 committed history、reader JSONL、
writer winner、crash version、hash mismatch 和 abort 不变量。

## 8. 科学边界

### 8.1 G22 不需要再次占用 GPU

G22 验证的是 host control plane：请求任务协调、policy state 的文件事务、接收 hash 发布门和进程
崩溃恢复。这些不变量不依赖 tensor 数值或 CUDA kernel。

真实 GPU 权重传输和 receiver hash readback 已由 M4、G09、G13 覆盖。G22 没有伪造 GPU
transfer，也不把 Python task cancellation 当成 vLLM GPU 执行已抢占的性能测量。

### 8.2 advisory lock 边界

`flock` 是合作式锁。所有 KVForge writer/reader 遵守协议时，本机多进程结果成立；绕过 manager
直接改 JSON 的外部程序不受保护。本实验也没有声明 NFS、对象存储或多节点分布式文件系统上的
锁语义。

### 8.3 process crash 不等于整机断电

`os._exit(91)` 会跳过 Python 清理并模拟进程突然死亡，但不会切断主机电源，也不会破坏存储
设备缓存。file fsync + directory fsync 是正确的持久化协议；本报告没有声称完成真实 power-loss
或磁盘故障测试。

### 8.4 reader 规模边界

正式证据是 3 轮、每轮 4 reader 和 64 commit，不应外推为无限并发或数天 soak test。它证明
当前实现和当前主机上的预声明压力矩阵通过。

### 8.5 abort 语义边界

abort 保证已登记的 proxy task 被取消、更新窗口没有活跃登记任务，并在 `finally` 中完成 Router
accounting。上游服务或 GPU kernel 是否已经完成额外工作，仍取决于 aiohttp、vLLM 和底层运行时
对连接取消的响应。

## 9. 最终判定

G22 的代码、单元测试、三轮正式 fault injection、raw hash、正确性测试、报告和零基础教程均已
建立。按照 `RL_VLLM_COMPLIANCE.md` 的完成门槛，本项可以标记为 `已完成`。
