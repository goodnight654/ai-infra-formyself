# 从零理解 Policy Cache 并发、原子提交与崩溃恢复

> 对应 G22。目标不是“跑一个绿色测试”，而是从零理解为什么在线 RL 的权重、Policy Version、
> `cache_salt` 和正在生成的请求必须作为一个事务管理，以及怎样用真实多进程和硬退出证明实现。

## 0. 学完本章你能做什么

完成本章后，即使你此前没有接触过操作系统并发、KV Cache 或故障注入，也应该能：

1. 解释 KV Cache 是什么，以及为什么权重更新后旧 KV 不能直接复用；
2. 区分“文件写完了”“原子可见”和“掉电后持久”三个概念；
3. 解释 reader linearization、compare-and-swap 和 direct successor；
4. 解释 `reject`、`drain`、`abort` 三种 in-flight 策略；
5. 看懂 KVForge 的 Policy State JSON；
6. 手工运行单元测试和三轮正式 fault injection；
7. 从 raw JSONL 判断是否出现版本回退或 torn state；
8. 从 crash case 判断应该恢复旧版本还是新版本；
9. 验证 receiver hash mismatch 没有错误发布新 Policy；
10. 清楚说出本实验不能证明什么。

本章对应的正式报告是
[`reports/g22_policy_cache_fault_injection_report.md`](../reports/g22_policy_cache_fault_injection_report.md)，
权威 artifact 是
[`artifacts/g22_policy_cache_fault_injection.json`](../artifacts/g22_policy_cache_fault_injection.json)。

---

## 1. 前置知识：一次语言模型生成发生了什么

### 1.1 自回归生成

语言模型不是一次把整段答案全部算出来。它通常按 token 逐个生成：

```text
输入 token 1..N
      ↓
预测 token N+1
      ↓
把 N+1 放回上下文
      ↓
预测 token N+2
      ↓
重复
```

如果每生成一个新 token 都重新计算前面所有 token，计算量会非常大。因此推理引擎会保存注意力
层里历史 token 的 Key 和 Value 张量，这就是 KV Cache。

### 1.2 KV Cache 为什么依赖模型权重

可以把一个高度简化的 Key 计算写成：

```text
K = hidden_state × W_K
```

其中 `W_K` 是当前 Policy 的权重。训练一步之后，`W_K` 可能从 `W_K_old` 变成
`W_K_new`。即使输入 token 完全相同：

```text
K_old = hidden_state × W_K_old
K_new = hidden_state × W_K_new
```

两者通常不同。因此旧权重生成的 KV Block 不是新权重下合法的中间结果。

### 1.3 Prefix Cache 又是什么

很多请求共享相同前缀，例如同一个 system prompt。Prefix Cache 会按 token/block hash 保存已经
算过的 KV Block，后续请求命中时可以跳过重复 prefill。

这对普通静态模型非常有效，但在线 RL 中权重不断变化。如果 cache key 只包含 token，那么：

```text
旧 Policy + 相同 token  → 旧 KV block
新 Policy + 相同 token  → 错误命中旧 KV block
```

KVForge 给每个 Policy 一个独立 `cache_salt`。vLLM 计算 Prefix Cache hash 时把 salt 放进附加
信息，因此不同 Policy 不会共享同一个 cache namespace。

---

## 2. Policy State 的五个字段

打开任意正式 Policy State：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
jq . \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/inflight-abort/policy.json
```

你会看到类似：

```json
{
  "policy_version": 1,
  "weight_hash": "inflight-v1",
  "cache_salt": "kvforge-policy-1-e94901eed3de4e6d",
  "last_sync_step": 1,
  "updated_at_utc": "2026-07-16T17:03:21.239808+00:00"
}
```

逐个解释：

### 2.1 `policy_version`

这是逻辑版本号。每次成功发布 direct successor 时加一：

```text
0 → 1 → 2 → 3
```

它不是“训练尝试次数”。如果一次权重同步失败，候选不能发布，版本也不能增加。

### 2.2 `weight_hash`

这是当前接收端权重的身份。真实训练路径会对 vLLM receiver 的参数进行 readback hash，并与
trainer 期望值比较。

hash 相同不代表模型质量好，只代表两边比较的字节身份一致。

### 2.3 `cache_salt`

KVForge 根据版本和权重 hash 确定性生成 salt：

```text
kvforge-policy-{version}-{sha256(weight_hash) 的前 16 个十六进制字符}
```

因此：

- version 改变，salt 改变；
- weight hash 改变，salt 改变；
- state 文件中的 version/hash/salt 不一致时，加载会失败。

### 2.4 `last_sync_step`

它记录最近同步成功的训练 step。普通 successor 不允许倒退。

### 2.5 `updated_at_utc`

这是审计时间，不参与 cache key。加载 state 时会验证它至少是合法 ISO 时间。

---

## 3. 正确更新为什么必须是事务

假设系统按下面顺序更新：

```text
先把 policy_version 改成 1
然后传权重
```

如果权重传输失败，外部已经看到 version 1，但物理权重仍然是 version 0。这个状态是错误的。

再假设系统按下面顺序：

```text
先传权重
然后直接允许新请求
最后 reset cache
```

新请求可能在 reset 前命中旧 cache，也是不安全的。

最终安全顺序是：

```text
1. 关闭新请求入口
2. 处理正在运行的请求
3. 确认 active == 0
4. 同步/校验物理权重
5. reset 或隔离旧 cache
6. 原子发布新 Policy State
7. 重新接收请求
```

这里的“事务”不是数据库专属术语。它表示外部不能观察到一半旧、一半新的中间状态。

---

## 4. 第一类并发错误：两个 writer 同时提交

### 4.1 一个具体竞态

初始状态：

```text
durable version = 0
```

两个进程几乎同时读取：

```text
writer A: preview version 1, hash A
writer B: preview version 1, hash B
```

如果没有锁和 CAS，可能发生：

```text
A 写入 version 1
B 随后覆盖为 version 1
```

审计记录只看到 version 1，却不知道两个不同权重都曾声称自己是同一版本。A 已经发出的请求也
可能与文件里最终的 B 不一致。

### 4.2 direct successor

KVForge 的 commit 条件是：

```text
candidate.version == durable.version + 1
```

注意比较的是“锁内重新读取的 durable version”，不是当前 Python 对象很久以前缓存的值。

### 4.3 compare-and-swap

compare-and-swap 可以理解为：

```text
如果当前还是我预期的版本，就替换；
否则说明别人先提交了，我失败并重试。
```

G22 的 8-writer 竞争每轮都得到：

```text
1 committed
7 PolicyConflictError
```

winner 是哪个进程并不重要。调度器可以让任何一个先拿到锁；重要的是同一 successor 只能有一个
winner。

---

## 5. 第二类并发错误：reader 读到撕裂状态

### 5.1 什么是 torn read

假设 writer 直接打开 primary JSON 并覆盖。reader 可能在写到一半时读取：

```json
{"policy_version": 12, "weight_hash": "new-ha
```

这会产生 JSON 解析错误。

更隐蔽的情况是字段混合：

```text
policy_version = 12  来自新状态
weight_hash    = old 来自旧状态
cache_salt     = old 来自旧状态
```

即使 JSON 语法合法，语义也错误。

### 5.2 临时文件加原子 rename

正确做法不是直接改 primary，而是：

```text
完整写 temporary
      ↓
fsync temporary
      ↓
os.replace(temporary, primary)
```

同一文件系统内的 rename/replace 为 reader 提供名字切换的原子点。reader 看到的是完整旧文件或
完整新文件。

### 5.3 reader lock 和 refresh

KVForge reader 调用 `refresh()`：

```python
with shared_lock:
    payload = read_complete_primary_json()
    state = validate(payload)
```

writer 使用 exclusive lock。共享锁之间可以并行，但独占锁会与所有 reader/writer 互斥。

### 5.4 什么叫线性化

线性化不是要求 reader 看到每一个版本。例如 writer 很快提交：

```text
10 → 11 → 12
```

reader 可能只看到 10 和 12。这仍然正确。

真正的要求是：每次读取都可以放到某个单一时间点解释，并满足：

- 读到的 state 是一个真实提交过的完整 state；
- 同一个 reader 后来的读取不能回到更旧版本；
- 不出现字段混合。

---

## 6. 第三类错误：进程在持久化中间死亡

### 6.1 普通异常与硬退出不同

普通 Python 异常会执行：

```python
try:
    ...
finally:
    cleanup()
```

如果 fault injection 只是 `raise RuntimeError`，它不能证明进程突然死亡时的行为。

G22 使用：

```python
os._exit(91)
```

这会立即结束子进程，不执行 Python `finally`，也不刷新 Python 用户态对象。内核仍会关闭进程
文件描述符并释放 `flock`。

### 6.2 为什么需要 file fsync

`write()` 返回只表示数据交给了操作系统，不一定已经进入稳定存储。`fsync(temp)` 要求内核把
临时文件的数据和必要元数据提交到存储层。

### 6.3 为什么还需要 directory fsync

`os.replace` 改变的是目录项：primary 这个名字现在指向新 inode。为了增强掉电持久性，需要对
parent directory 执行 fsync。

顺序是：

```text
write temp
flush Python buffer
fsync temp file
os.replace
fsync parent directory
```

### 6.4 三个崩溃点应该看到什么

#### 崩在 temp fsync 之后、replace 之前

```text
primary = 完整旧状态
temp    = 完整新候选，但尚未发布
```

恢复必须读取旧 primary，并删除 orphan temp。

#### 崩在 replace 之后

```text
primary = 完整新状态
temp    = 已经被 rename，不存在
```

当前运行中的文件系统视图应该读取新状态。

#### 崩在 directory fsync 之后

新状态和目录项都已经完成协议，恢复应读取新状态。

### 6.5 这是否等于真实断电测试

不是。进程硬退出不会切断主机电源，也不会模拟磁盘控制器损坏。G22 证明的是 process-crash
recovery 和协议阶段行为；报告明确不声称完成 power-loss certification。

---

## 7. 第四类错误：逻辑版本与物理权重不一致

### 7.1 expected 与 observed

trainer 计算期望接收端 hash：

```text
expected_weight_hash
```

权重同步完成后，从 vLLM receiver 读取：

```text
observed_weight_hash
```

只有两者相同，候选 Policy 才能发布。

### 7.2 为什么不能只信请求参数

如果 API body 只有：

```json
{"weight_hash": "abc"}
```

它只代表调用方声称权重是 `abc`，不代表 receiver 真的持有 `abc`。强证据必须来自独立 readback：

```json
{
  "weight_hash": "expected-from-trainer",
  "receiver_weight_hash": "observed-from-receiver"
}
```

### 7.3 mismatch 时什么都不能发布

G22 故意使用：

```text
candidate = expected-receiver-hash
observed  = corrupted-receiver-hash
```

随后比较：

- `PolicyState before == PolicyState after`；
- state file SHA-256 before == after；
- policy version 仍然为 0；
- 异常类型为 `WeightHashMismatchError`。

这比“代码抛异常”更强，因为它还证明没有先写文件再抛异常。

---

## 8. in-flight 请求的三种处理模式

### 8.1 `reject`

含义：如果有请求正在运行，更新立即失败。

优点：

- 行为最保守；
- 不取消用户请求；
- 控制面简单。

缺点：

- 高负载下更新可能长期拿不到空窗；
- 调用方需要稍后重试。

### 8.2 `drain`

含义：先停止接收新请求，然后等待已有请求自然完成。

优点：

- 不主动中断已有响应；
- 最终可以建立空窗。

缺点：

- 最慢请求决定更新等待时间；
- 流式长请求可能让 drain 很久。

### 8.3 `abort`

含义：停止新请求，并取消所有已登记的 proxy asyncio task。

优点：

- 快速建立更新窗口；
- 适合在线 RL 的明确 step boundary。

缺点：

- 客户端连接会被中断；
- 上游和 GPU 可能需要额外时间响应取消；
- 必须保证所有 `finally` accounting 正确执行。

### 8.4 为什么还要阻止新登记

只取消当前 32 个任务但继续接收新任务，会出现：

```text
active 32
abort
active 0
新请求进入
active 1
commit 新 Policy
```

更新窗口又被破坏。因此协调器先把 `accepting` 设为 false，之后才处理旧任务。直到 commit 完成，
新请求登记都会收到 `InFlightUpdateError`。

### 8.5 为什么注销必须写在 `finally`

请求可能：

- 正常返回 200；
- 上游返回 500；
- 网络异常；
- 客户端断开；
- 被 policy update 取消。

任何一条路径忘记注销，`active_count` 就会永久大于 0。Router proxy 使用 `finally` 同时完成：

```text
router.complete(replica_id)
inflight.complete_current()
```

---

## 9. 阅读实现代码

本章涉及四个主要入口。

### 9.1 Policy State

文件：
[`kvforge/kv/policy_version.py`](../kvforge/kv/policy_version.py)

重点搜索：

```bash
rg -n "class PolicyVersionManager|def refresh|def commit|def recover|fsync|os.replace" \
  kvforge/kv/policy_version.py
```

阅读顺序：

1. `PolicyState`；
2. `_validate_state()`；
3. `_locked()`；
4. `refresh()`；
5. `preview()`；
6. `commit()`；
7. `_persist_locked()`；
8. `_remove_orphan_temps_locked()`。

### 9.2 in-flight 协调器

文件：
[`kvforge/kv/policy_transaction.py`](../kvforge/kv/policy_transaction.py)

```bash
rg -n "class InFlight|register_current|quiesce|resume" \
  kvforge/kv/policy_transaction.py
```

观察 `quiesce()` 的顺序：

```text
validate mode/timeout
accepting = false
snapshot active tasks
reject / drain / cancel
wait for task finalizers
verify active_after == 0
return QuiesceResult
```

### 9.3 Router 集成

文件：
[`kvforge/serve/router.py`](../kvforge/serve/router.py)

```bash
rg -n "inflight|_policy_update_lock|receiver_weight_hash|update_policy" \
  kvforge/serve/router.py
```

重点看 `update_policy()` 的 `try/finally`。无论 reset、preview、hash gate 或 commit 哪一步失败，
`self.inflight.resume()` 都必须执行。

### 9.4 Proxy 请求生命周期

文件：
[`kvforge/serve/api_server.py`](../kvforge/serve/api_server.py)

```bash
rg -n "register_current|CancelledError|complete_current|inflight_mode" \
  kvforge/serve/api_server.py
```

取消请求会记录内部状态 499，然后重新抛出 `CancelledError`，最后完成两个 accounting。

---

## 10. 建立运行环境

进入项目：

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
```

确认分支：

```bash
git branch --show-current
```

预期：

```text
codex/kvforge-rl-vllm
```

确认 Python 能导入项目：

```bash
python -c "from kvforge.kv import PolicyVersionManager; print(PolicyVersionManager)"
```

如果 ADS 环境污染系统库，统一清掉 `LD_LIBRARY_PATH`：

```bash
env -u LD_LIBRARY_PATH python -c "import json; print('python ok')"
```

正式 runner 不需要 GPU。原因不是使用模拟器替代 GPU，而是 G22 的对象本来就是 host-side control
plane。真实 GPU 权重传输和 hash 已在前面里程碑实测。

---

## 11. 先运行快速单元测试

命令：

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q \
  tests/unit/test_policy_version.py \
  tests/unit/test_policy_transaction.py \
  tests/unit/test_router_policy_transaction.py
```

这些测试分别验证：

- state 持久化和 cache salt；
- stale writer conflict；
- receiver hash mismatch；
- orphan temp 恢复；
- 12 个登记任务的 abort；
- reject 不误取消任务；
- Router `update_policy()` 的真实集成顺序。

如果测试卡住，先检查：

```bash
ps -ef | rg 'pytest|run_g22|policy_cache'
```

正常单元测试不应该留下子进程。

---

## 12. 运行正式三轮 fault injection

### 12.1 为什么正式运行前必须 clean

artifact 必须绑定真正运行的代码。如果工作区有未提交改动，`git rev-parse HEAD` 不能完整描述运行
内容。

检查：

```bash
git status --short
```

正式运行前应该没有输出。runner 自己也会检查；dirty 时会直接拒绝。

### 12.2 正式命令

```bash
env -u LD_LIBRARY_PATH \
python scripts/run_g22_policy_cache_stress.py --repeats 3
```

默认维度：

```text
reader processes per repeat = 4
normal commits per repeat    = 64
contending writers           = 8
in-flight requests           = 32
crash phases                 = 3
```

### 12.3 成功输出

关键聚合应为：

```json
{
  "passing_repeats": 3,
  "total_reader_observations": 1565,
  "total_normal_commits": 192,
  "total_contention_conflicts": 21,
  "total_hard_crashes": 9,
  "total_hash_mismatches_rejected": 3,
  "total_inflight_requests_aborted": 96
}
```

reader observation 总数受进程调度影响，重新运行可能略有变化；不应把 1,565 写成通用常数门槛。
真正固定的门槛是：每轮有非空、单调、合法的 reader history，并最终观察到 version 64。

### 12.4 退出码

整个 runner 成功时退出 0。内部 crash child 预期退出 91；这不是整个实验失败，而是被验证的故障。

---

## 13. 用 jq 审计总 artifact

### 13.1 总体是否通过

```bash
jq -e '.pass == true and (.validation_failures | length) == 0' \
  artifacts/g22_policy_cache_fault_injection.json
```

退出码 0 才通过。

### 13.2 是否绑定实现提交

```bash
jq '.implementation_commit, .provenance.git' \
  artifacts/g22_policy_cache_fault_injection.json
```

正式值：

```text
1a507bee4358cedd9981d2348d7ee206a9443f73
```

并且 `dirty` 必须为 false。

### 13.3 查看每轮摘要

```bash
jq -r '
  .repeats[] |
  [
    .repeat,
    .reader_linearization.total_observations,
    .writer_contention.committed,
    .writer_contention.conflicts,
    .inflight_abort.abort.aborted
  ] | @tsv
' artifacts/g22_policy_cache_fault_injection.json
```

预期三行，每行 committed=1、conflicts=7、aborted=32。

---

## 14. 手工审计 reader linearization

### 14.1 看 committed history

```bash
jq 'length, .[0], .[-1]' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/reader-linearization/committed-states.json
```

预期：

```text
65
version 0 state
version 64 state
```

为什么是 65？因为包含初始 version 0 和后续 64 次 commit。

### 14.2 看一个 reader 的前后记录

```bash
reader=benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/reader-linearization/reader-0.jsonl
head -1 "$reader" | jq .
tail -1 "$reader" | jq .
```

每行包含：

```text
monotonic_ns
pid
state
```

`monotonic_ns` 用来记录同一主机上的顺序，不是可跨主机比较的 UTC 时间。

### 14.3 检查版本是否回退

```bash
jq -r '.state.policy_version' "$reader" \
  | awk 'NR > 1 && $1 < previous { bad=1 } { previous=$1 } END { exit bad }'
echo $?
```

输出 0 表示没有回退。

### 14.4 为什么只检查版本还不够

版本单调不能排除字段混合。因此 correctness test 会把每一行完整 `state` 与
`committed-states.json` 中同版本对象进行精确比较。

运行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q tests/correctness/test_g22_artifact.py \
  -k reader_histories
```

---

## 15. 手工审计 writer contention

列出一轮的状态：

```bash
jq -r '[.writer_index, .status, (.error_type // "-")] | @tsv' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/writer-contention/writer-*.json
```

你应该看到一个 `committed` 和七个 `conflict`。

查看最终 durable state：

```bash
jq . \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/writer-contention/policy.json
```

再从总 artifact 查看 winner：

```bash
jq '.repeats[0].writer_contention.winner' \
  artifacts/g22_policy_cache_fault_injection.json
```

两者必须完全相等。

---

## 16. 手工审计 crash recovery

### 16.1 三个 case

```bash
for phase in after_temp_fsync after_replace after_directory_fsync; do
  jq '{phase, exit_code, expected_recovered_version, recovered, orphan_temps_before_recovery, orphan_temps_after_recovery}' \
    "benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/crash-recovery/$phase/case.json"
done
```

### 16.2 pre-replace crash

检查：

```bash
jq '.primary_before_recovery.policy_version,
    .recovered.policy_version,
    (.orphan_temps_before_recovery | length),
    (.orphan_temps_after_recovery | length)' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/crash-recovery/after_temp_fsync/case.json
```

预期：

```text
0
0
1
0
```

含义：新候选只存在 orphan temp 中，primary 从未切换；恢复删除 orphan。

### 16.3 post-replace crash

```bash
jq '.primary_before_recovery.policy_version,
    .recovered.policy_version' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/crash-recovery/after_replace/case.json
```

预期两者都是 1。

---

## 17. 手工审计 hash mismatch

```bash
jq . \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/hash-mismatch/case.json
```

重点字段：

```bash
jq '{
  error_type: .error.type,
  before_version: .before.policy_version,
  candidate_version: .candidate.policy_version,
  after_version: .after.policy_version,
  state_bytes_unchanged,
  before_sha: .state_file_sha256_before,
  after_sha: .state_file_sha256_after
}' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/hash-mismatch/case.json
```

正确关系：

```text
before = 0
candidate = 1
after = 0
before_sha == after_sha
```

如果 after 变成 1，即使随后又 rollback，也说明错误状态曾经可能对 reader 可见，不能通过本门槛。

---

## 18. 手工审计 in-flight abort

```bash
jq '{reject, abort, old_policy, new_policy, registry_after_resume}' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/inflight-abort/case.json
```

检查取消 ID 是否完整：

```bash
jq -e '.abort.cancelled_request_ids == ([range(0; 32)])' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/inflight-abort/case.json
```

检查所有旧请求都观察到 version 0：

```bash
jq -e 'all(.request_observations[]; .policy_version == 0)' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/inflight-abort/case.json
```

检查新 salt：

```bash
jq -e '.old_policy.cache_salt != .new_policy.cache_salt' \
  benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/inflight-abort/case.json
```

三条命令都应退出 0。

---

## 19. 重新计算 raw 文件 hash

artifact 为每轮 26 个 raw 文件保存：

```text
path
bytes
sha256
```

查看第一个：

```bash
jq '.repeats[0].raw_files[0]' \
  artifacts/g22_policy_cache_fault_injection.json
```

手工校验：

```bash
path=$(jq -r '.repeats[0].raw_files[0].path' \
  artifacts/g22_policy_cache_fault_injection.json)
expected=$(jq -r '.repeats[0].raw_files[0].sha256' \
  artifacts/g22_policy_cache_fault_injection.json)
actual=$(sha256sum "$path" | awk '{print $1}')
test "$actual" = "$expected"
echo $?
```

输出 0 表示这个 raw 文件未被修改。正式 correctness test 会自动校验全部 78 个文件。

---

## 20. 运行正式 artifact correctness test

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q tests/correctness/test_g22_artifact.py
```

正式结果：

```text
8 passed
```

这 8 组断言覆盖：

1. clean implementation commit；
2. 正式压力维度和聚合；
3. 78 个 raw 文件 SHA-256；
4. reader committed history；
5. writer CAS；
6. 三个 crash phase；
7. hash mismatch；
8. in-flight abort closed window。

---

## 21. 运行项目完整回归

基础环境：

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q
```

vLLM 环境：

```bash
env -u LD_LIBRARY_PATH \
PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
../.venv-vllm/bin/python -m pytest -q
```

两个环境的可选依赖不同：基础环境通常跳过 vLLM plugin test，vLLM 环境通常跳过 TRL reference
test。skip 必须有明确原因，不能把失败伪装成 skip。

---

## 22. API 调用方式

### 22.1 默认 reject

```bash
curl -sS -X POST http://127.0.0.1:8000/kvforge/policy/update \
  -H 'Content-Type: application/json' \
  -d '{
    "weight_hash": "EXPECTED_HASH",
    "receiver_weight_hash": "OBSERVED_HASH",
    "last_sync_step": 10,
    "reset_cache": true,
    "inflight_mode": "reject"
  }' | jq .
```

如果有活跃请求，返回 409。

### 22.2 drain

```json
{
  "inflight_mode": "drain",
  "inflight_timeout_s": 30.0
}
```

服务停止新登记，等待旧请求结束。超时则更新失败并重新打开入口。

### 22.3 abort

```json
{
  "inflight_mode": "abort",
  "inflight_timeout_s": 10.0
}
```

已登记请求会被取消。调用方必须接受客户端请求中断这一产品语义。

### 22.4 成功响应字段

```json
{
  "policy": {"policy_version": 1},
  "prefix_reset_status": {"replica-0": 200},
  "inflight": {
    "mode": "abort",
    "active_before": 32,
    "active_after": 0,
    "aborted": 32,
    "drained": 0
  },
  "receiver_hash_verified": true
}
```

这里 `receiver_hash_verified=true` 只表示请求提供的 observed 值等于 expected 值。observed 值是否
真的来自 receiver readback，仍由调用方数据来源决定。GRPO trainer 路径使用真实 receiver hash。

---

## 23. 常见故障与定位

### 23.1 正式 runner 报 dirty worktree

症状：

```text
formal G22 run requires a clean implementation commit
```

处理：

```bash
git status --short
```

不要为了跑实验丢弃不认识的改动。先确认改动属于谁；正式结果必须在确认过的提交上运行。

### 23.2 reader 没看到 final version

可能原因：

- reader 子进程启动失败；
- lock file 权限错误；
- writer 提前异常；
- 机器负载极高，3 秒观察窗口不足；
- raw JSONL 无法 flush。

定位：

```bash
find benchmarks/raw/g22_policy_cache -name 'reader-*.jsonl' -printf '%p %s bytes\n'
tail -1 benchmarks/raw/g22_policy_cache/1a507bee4358/repeat-1/reader-linearization/reader-0.jsonl
```

不要直接放宽门槛。先判断是调度延迟还是状态协议错误。

### 23.3 contender 不止一个 committed

这是严重错误，说明 CAS 或跨进程锁失效。检查：

```bash
rg -n "LOCK_EX|_read_state_locked|PolicyConflictError" \
  kvforge/kv/policy_version.py
```

如果 state 位于不支持预期 `flock` 语义的网络文件系统，本机结论不能直接迁移。

### 23.4 crash child 不是 91

可能是 fault phase 名称不匹配，导致 child 正常提交并退出 0；也可能 child 在 fault point 前异常。

查看 case 和 runner traceback，不要把任意非零退出都当作预期崩溃。

### 23.5 orphan 没清理

检查 primary 是否先通过完整验证。恢复逻辑不应该在 primary 损坏时盲目删除可能用于取证的所有
临时文件。

### 23.6 abort 后 active 仍非零

重点检查 proxy 的所有退出路径是否执行：

```text
inflight.complete_current()
router.complete()
```

也要检查任务是否吞掉 `CancelledError` 后继续无限运行。

### 23.7 hash mismatch 但 version 增加

这是发布顺序错误。hash gate 必须在 `_persist_locked()` 之前，不能先 commit 再 rollback。因为 rollback
之前可能已经有 reader 观察到错误版本。

---

## 24. 如何读懂性能数字

正式 artifact 给出：

```text
repeat elapsed mean ≈ 2.267 s
abort coordination mean ≈ 0.000183 s
```

正确解释：

- repeat elapsed 是当前主机上这一组 Python/文件系统压力用例的总耗时；
- abort elapsed 是 32 个本地 asyncio 等待任务的取消协调时间。

错误解释：

- “真实 vLLM 请求可以在 0.183 ms 内全部停止”；
- “GPU kernel 已经在 0.183 ms 内释放”；
- “生产系统更新停顿只有 0.183 ms”；
- “所有文件系统都能得到相同结果”。

真实端到端停顿还包含：

```text
HTTP cancellation propagation
upstream engine scheduling
weight transfer
receiver hash readback
prefix cache reset
sleep/wake
policy file commit
```

这些需要单独的端到端 benchmark。

---

## 25. 科学与工程边界

### 25.1 已经证明

- 当前实现提交上的本机多进程 reader/writer 协议；
- 3×4 reader、3×64 commit 的线性化历史；
- 3 轮 8-writer 单 winner CAS；
- 三个持久化阶段共 9 次 process hard crash；
- 3 次 receiver mismatch 不发布；
- 96 个登记任务 abort 和 closed admission window；
- 所有正式 raw 文件 hash 可追溯。

### 25.2 没有证明

- 不合作的外部程序直接覆盖 JSON 时仍安全；
- NFS/多节点/对象存储上的锁和 rename 语义；
- 主机断电或硬盘损坏恢复；
- 无限进程、无限时长 soak；
- 真实 HTTP/vLLM abort 延迟；
- 新 Policy 的模型质量；
- hash 算法之外的恶意碰撞安全认证。

### 25.3 为什么明确边界很重要

一个实验真正有价值的部分不只是绿色结果，还包括它排除了哪些错误，以及哪些风险仍需要下一层
验证。把 process crash 写成 power-loss，把 asyncio cancel 写成 GPU preemption，都会让报告失真。

---

## 26. 从本章回到整个 RL 闭环

完整流程可以串起来：

```text
vLLM rollout under policy N
        ↓
reward + GRPO loss
        ↓
FSDP/optimizer update
        ↓
pause request admission
        ↓
drain or abort in-flight rollout
        ↓
NCCL/IPC weight transfer
        ↓
receiver hash readback
        ↓
reset/namespace old prefix cache
        ↓
atomic Policy N+1 commit
        ↓
new cache_salt
        ↓
resume rollout under policy N+1
```

前面的章节分别验证训练、传输、Sleep、vLLM、Prefix Cache 和双 GPU 放置；G22 验证最后容易被
忽视的控制面竞态和崩溃路径。

---

## 27. 练习

### 练习 1：解释 skip version

一个 reader 观察到版本：

```text
0, 1, 4, 4, 7
```

问题：这是否违反线性化？

答案：不一定。跳过 2、3、5、6 是允许的，重复读取 4 也允许。只要每个 state 都是完整提交且没有
回退即可。

### 练习 2：发现版本回退

序列：

```text
0, 2, 3, 2, 4
```

这里的第二个 2 是错误，因为同一 reader 在看到 3 之后回到了旧版本。

### 练习 3：判断 crash 恢复

如果 fault 发生在 `fsync(temp)` 后但 `os.replace` 前，primary 应该是什么版本？

答案：旧版本。新候选尚未到达发布线性化点。

### 练习 4：判断 hash gate 顺序

下面哪种顺序正确？

```text
A. commit → compare receiver hash → rollback on mismatch
B. compare receiver hash → commit only on equality
```

答案：B。A 可能短暂暴露错误版本。

### 练习 5：选择 in-flight mode

交互式用户请求不能中断，更新可以晚几十秒：选择 `drain`。

在线 RL 有严格 step boundary，旧 rollout 必须停止：选择 `abort`。

只允许运维在空闲时更新：选择默认 `reject`。

### 练习 6：扩大压力但不覆盖正式结果

可以输出到临时路径：

```bash
env -u LD_LIBRARY_PATH python scripts/run_g22_policy_cache_stress.py \
  --repeats 1 \
  --reader-processes 8 \
  --writes 256 \
  --contenders 16 \
  --inflight-requests 128 \
  --output /tmp/g22-expanded.json
```

注意 runner 的 raw 根仍按 implementation commit 管理；做探索实验前先备份正式 raw，或在独立
worktree/分支执行，避免覆盖正式证据。

---

## 28. 术语表

| 术语 | 本章含义 |
| --- | --- |
| KV Cache | 保存历史 token 注意力 K/V 的推理缓存 |
| Prefix Cache | 跨请求复用相同前缀 KV Block 的缓存 |
| Policy | 当前用于 rollout/serving 的模型权重状态 |
| Policy Version | Policy 的单调逻辑版本 |
| cache salt | 隔离不同 Policy Prefix Cache namespace 的附加值 |
| durable state | 已写入权威状态文件的 Policy State |
| candidate | preview 出来但尚未发布的下一状态 |
| direct successor | durable version 正好加一的候选 |
| CAS | 只有 durable state 仍等于预期时才提交 |
| linearization point | 一个并发操作可以被视为瞬间生效的时间点 |
| torn read | 读取到部分写入或混合字段的状态 |
| fsync | 请求内核把文件或目录变更提交到稳定存储层 |
| atomic replace | 名字从旧完整文件一次切换到新完整文件 |
| orphan temp | 崩溃后未被 rename/清理的临时文件 |
| in-flight | 已被服务接收但尚未结束的请求 |
| drain | 停止新请求并等待旧请求自然结束 |
| abort | 主动取消旧请求以建立更新空窗 |
| receiver hash | 从物理接收模型读回的权重身份 |
| fault injection | 在预声明位置主动制造故障来验证恢复路径 |

---

## 29. 最终验收清单

在把 G22 标记完成前，逐项确认：

- [ ] 能解释旧 Policy KV 为什么不能给新 Policy 使用；
- [ ] `policy_version`、`weight_hash`、`cache_salt` 保持一致；
- [ ] reader 使用 refresh 和共享锁；
- [ ] writer 在独占锁内重新读取 durable state；
- [ ] 同一 successor 只有一个 winner；
- [ ] temp file 唯一并执行 file fsync；
- [ ] replace 后执行 parent-directory fsync；
- [ ] crash orphan 可恢复清理；
- [ ] receiver mismatch 在 commit 前拒绝；
- [ ] request admission 在更新窗口关闭；
- [ ] abort 后 active=0；
- [ ] 所有请求退出路径在 `finally` 注销；
- [ ] 三轮正式矩阵全部通过；
- [ ] raw 文件路径、字节数和 SHA-256 可追溯；
- [ ] correctness test 全部通过；
- [ ] 报告没有把 process crash 写成 power-loss；
- [ ] 报告没有把 asyncio cancel 延迟写成真实 vLLM 性能。

当这些条件全部满足，Policy-Versioned KV Cache 才从“正常路径能跑”提升为“并发和进程崩溃
路径有可审计证据”。
