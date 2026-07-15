# Kubernetes AI 资源编排与调度教程

## 1. 学习目标与证据边界

这一阶段解决的问题不是“会写 Deployment”，而是：面对 CPU/GPU、共享存储、高速网络、私有镜像和不同优先级的 AI workload，如何把资源需求转换为可执行的调度约束，并用可解释指标优化放置结果。

本仓库提供两层实现：

1. `orchestration/resource_scheduler.py`：可在无集群环境运行的 queue → filter → score → reserve 模拟器，用于理解算法和做受控实验。
2. `orchestration/k8s/`：映射到 Kubernetes API 的 ResourceQuota、PriorityClass、requests/limits、PVC、NetworkPolicy、image pre-pull、topology spread 和 scheduler profile。

当前主机有 Podman，但没有 `kubectl`、kind 或 minikube。因此本轮已完成 Python correctness 和 YAML 策略校验，**没有声称真实 Kubernetes API、CSI、CNI 或 NVIDIA GPU Operator 已验收**。

## 2. 架构与职责边界

```text
Workload spec / queue
        |
        v
QueueSort(priority)
        |
        v
Filter: CPU/Memory/GPU + labels + storage + network
        |
        v
Score: resource fit + balance + image locality
       + topology spread + GPU conservation + network headroom
        |
        v
Reserve -> Bind -> kubelet/container runtime
        |                 |        |        |
        |                 |        |        +-- registry/image cache
        |                 |        +----------- CNI/NetworkPolicy
        |                 +-------------------- CSI/PV/PVC
        +-------------------------------------- device plugin/GPU Operator
```

Kubernetes Scheduling Framework 将一次 Pod 调度分为 scheduling cycle 和 binding cycle，并提供 QueueSort、PreFilter、Filter、Score、Reserve、Permit、PreBind、Bind 等扩展点。本地模拟器只实现最重要的 QueueSort/Filter/Score/Reserve 语义，目的是可测试地学习决策，而不是替代 kube-scheduler。

## 3. 五类资源如何建模

### 3.1 CPU 与内存

- `requests` 是 scheduler 的放置依据；节点实际利用率低不代表还能调度，已承诺 requests 才是容量账本。
- CPU limit 主要表现为 throttling；memory limit 超过后可能 OOM kill。
- 在线服务通常让 request 接近稳定工作集，batch workload 可以适当提高 limit/request ratio，但要用历史 p95/p99 使用量校准。
- Namespace 用 ResourceQuota 控制总承诺，用 LimitRange 阻止漏填默认值。

### 3.2 GPU、MIG 与共享 GPU

Kubernetes core 通过 device plugin 暴露整数 extended resource，例如 `nvidia.com/gpu`。这类资源不可超卖，请求和限制应一致，也不能直接填写 `0.5 GPU`。

三种常见模式：

| 模式 | 调度资源 | 隔离 | 适合场景 |
|---|---|---|---|
| exclusive GPU | `nvidia.com/gpu: 1` | 整卡 | 训练、大模型推理 |
| MIG | profile resource，例如 `nvidia.com/mig-*` | 硬件级显存/故障隔离 | 可预测的小模型服务 |
| time-slicing | device plugin replicas，建议重命名为 `.shared` | 无显存/故障隔离 | 开发、小负载、提高可见利用率 |

`orchestration/k8s/gpu/nvidia-time-slicing-config.yaml` 使用 `renameByDefault: true` 和 `failRequestsGreaterThanOne: true`，让共享资源与独占资源名称分离，并阻止“请求两个 share 就得到两倍算力”的误解。NVIDIA 官方明确说明 time-slicing 不提供 MIG 的显存和故障隔离。

本地模拟器的 `gpu_units` 是“设备插件向 scheduler 暴露的整数单位”，可以映射整卡、MIG instance 或 time-slice replica，但不能混用不同隔离语义做容量比较。

### 3.3 共享存储

- PVC 是 workload 对存储的请求，PV 是实际资源，StorageClass 决定动态供给方式。
- 多节点同时挂载模型/数据缓存需要 CSI 后端真正支持 `ReadWriteMany`；仅在 YAML 写 RWX 不会凭空创建共享文件系统。
- `shared-model-cache` 显式请求 `storageClassName: shared-rwx`。目标集群必须把它映射到 NFS、CephFS 或云文件系统等真实 provisioner。
- 大规模模型加载还要关注元数据 QPS、吞吐、首轮缓存风暴和读写一致性，不能只看 PVC 容量。

### 3.4 网络

Kubernetes 默认按 CPU/内存/扩展资源调度，不原生承诺“每 Pod 80 Gbps”。本项目分两级处理：

1. 使用 `infra.example.com/network-tier=high` 节点标签作为硬约束，适合简单的 RoCE/IB 节点池。
2. 若网络设备插件能暴露 RDMA VF/HCA，则把它作为整数 extended resource 请求；带宽保证仍需 CNI、QoS 和交换网络共同实现。

NetworkPolicy 只控制 L3/L4 允许关系，而且必须由支持它的 CNI 执行。仓库提供 default-deny 和 inference ingress/DNS egress 示例；应用前必须补齐网关 namespace 和对象存储/监控出口规则。

### 3.5 镜像

- 镜像 tag 固定版本，不使用 `latest`；生产环境进一步锁 digest。
- `imagePullSecrets` 只引用 Secret 名称，不把凭据提交进 Git。
- `IfNotPresent` 配合 DaemonSet pre-pull 减少大镜像冷启动。
- ImageLocality 只能是软评分：已有镜像的节点资源不够时，必须选择可行节点并拉取镜像，不能为了 cache 违反 CPU/GPU/拓扑约束。

## 4. 调度器代码设计思路

### 4.1 输入模型

Node 保存：allocatable、used、labels、storage classes、cached images 和同一 workload group 的已有副本数。Workload 保存：priority、五维资源、required labels、storage class、image、group 和策略。

资源全部归一到便于审计的单位：millicores、MiB、GPU 整数单位、GiB 和 Gbps。输入阶段拒绝负数，避免错误容量进入评分。

### 4.2 QueueSort

```python
workloads.sort(key=lambda item: (-item.priority, item.name))
```

高优先级先尝试，名称只用于确定性 tie-break。模拟器不实现 preemption：后到的高优先级任务不会驱逐已 reserve 的任务。真实集群是否允许抢占由 PriorityClass 的 `preemptionPolicy` 决定。

### 4.3 Filter

Filter 只处理硬约束：

```text
每一维 available >= request
required_labels 全部匹配
storage_class 在节点可访问集合中
```

一个节点可能同时返回多个拒绝原因，方便定位 Pending 根因，而不是只报告第一个错误。

### 4.4 Score

总分由六个 0–1 component 加权后映射到 0–100：

- resource fit：binpack 偏高利用率，spread 偏低利用率，balanced 偏约 65% 使用率。
- balance：惩罚 CPU/内存/GPU/存储/网络维度之间的利用率偏斜。
- image locality：镜像已缓存得 1，否则得 0。
- topology spread：同 group 副本越多分数越低。
- GPU conservation：CPU-only workload 优先非 GPU 节点。
- network headroom：放置后剩余带宽比例。

权重不是“真理”。正确优化过程是先定义 SLO/成本目标，再用回放 workload 调整权重，最后在 shadow scheduler 或独立 schedulerName 上灰度，而不是直接替换生产默认 scheduler。

### 4.5 Reserve

选中节点后立即扣减各维资源、增加 group 副本数并记录镜像缓存。这让后续 workload 看到新的容量状态，测试能够复现资源竞争。真实 Scheduling Framework 的 Reserve/Unreserve 还要处理 Bind 失败回滚和并发竞态，本模拟器没有实现该部分。

## 5. 本地复现实验

```bash
# 复杂 CPU/GPU/存储/网络/镜像场景
python orchestration/resource_scheduler.py \
  --scenario orchestration/scenarios/mixed_ai_cluster.json \
  --output benchmarks/k8s_scheduler_decisions.json

# binpack / balanced / spread 策略对照
python scripts/run_k8s_scheduler_experiments.py

# 16 个 Kubernetes API 对象的仓库策略校验
python orchestration/validate_manifests.py \
  --root orchestration/k8s \
  --output benchmarks/k8s_manifest_validation.json

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_resource_scheduler.py \
  tests/test_k8s_manifests.py \
  tests/test_k8s_scheduler_experiments.py
```

复杂场景实际决策：

| priority | workload | 结果 | 节点 |
|---:|---|---|---|
| 1000 | urgent-inference | scheduled | gpu-01 |
| 500 | distributed-trainer | scheduled | gpu-02 |
| 100 | feature-preprocess | scheduled | cpu-01 |
| 50 | oversized-gpu-job | unschedulable | 无 |

策略实验：

| 策略 | 放置节点数 | 最大节点 CPU 利用率 | image hit | 结论 |
|---|---:|---:|---:|---|
| balanced | 1 | 100% | 3 | 65% 目标与镜像局部性共同促成集中 |
| binpack | 1 | 100% | 3 | 保留一个完整 16-core 空闲块，利于后续大任务 |
| spread | 2 | 75% | 2 | 降低热点，但多占节点且多一次冷镜像 |

总集群 CPU 利用率三者相同；区别在碎片、热点、故障域和冷启动。只比较平均利用率无法评价调度质量。

## 6. Manifests 的应用顺序

目标集群先决条件：支持目标 Kubernetes API 的 `kubectl`、可执行 NetworkPolicy 的 CNI、真实 `shared-rwx` StorageClass、NVIDIA device plugin/GPU Operator、已创建私有 registry Secret、已给节点打标签。

```bash
# 1. 客户端语法检查；这不是 server schema 验收
kubectl apply --dry-run=client -f orchestration/k8s/base/namespace-policy.yaml

# 2. 创建 namespace / quota / priorities
kubectl apply -f orchestration/k8s/base/namespace-policy.yaml

# 3. 用命令创建 Secret，避免明文凭据进入仓库
kubectl -n ai-infra create secret docker-registry registry-credentials \
  --docker-server='<registry>' --docker-username='<user>' \
  --docker-password='<token>'

# 4. 先确认 shared-rwx 存在，再创建 PVC
kubectl get storageclass shared-rwx
kubectl apply -f orchestration/k8s/storage/shared-cache-pvc.yaml
kubectl -n ai-infra wait --for=jsonpath='{.status.phase}'=Bound pvc/shared-model-cache --timeout=5m

# 5. 网络策略、镜像预热和 workload
kubectl apply -f orchestration/k8s/network/network-policies.yaml
kubectl apply -f orchestration/k8s/images/prepull-daemonset.yaml
kubectl apply -f orchestration/k8s/workloads/
```

`kube-scheduler-config.yaml` 不是普通 workload manifest，不能简单 `kubectl apply` 后期待生效。应把它挂载给独立的第二 scheduler，或通过受管集群支持的 scheduler 配置机制部署；workload 只有设置 `schedulerName: ai-infra-scheduler` 才会使用它。先在 shadow/测试 namespace 验证，再考虑生产迁移。

## 7. 真实集群验收清单

```bash
kubectl get nodes -L infra.example.com/accelerator,infra.example.com/network-tier
kubectl describe node | grep -A8 -E 'Allocatable|nvidia.com'
kubectl -n ai-infra get quota,limitrange,pvc,pod -o wide
kubectl -n ai-infra get events --sort-by=.lastTimestamp
kubectl -n ai-infra describe pod <pending-pod>
kubectl -n ai-infra rollout status deployment/vllm-inference
kubectl -n ai-infra get networkpolicy
```

至少验证：GPU allocatable 与物理/共享模式一致、PVC Bound 且跨节点读写符合预期、default-deny 真正被 CNI 执行、私有镜像能拉取、PDB/优先级符合预期、Pending 原因可解释、节点故障和镜像冷启动不会突破 SLO。

## 8. 优化路线

1. 从真实 Pod spec、节点 allocatable、events 和 image inventory 生成离线回放数据。
2. 基线对比默认 scheduler、MostAllocated、RequestedToCapacityRatio 与自定义权重。
3. 同时看：调度成功率、Pending 时间、p95 启动时间、GPU allocation、CPU/memory 碎片、PVC bind 时间、跨区流量和抢占次数。
4. 对 online/batch 使用不同 scheduler profile 或 node pool，不用一个权重满足全部 workload。
5. 先 shadow score，再 canary namespace，最后逐步扩大；保留回滚到 `default-scheduler` 的路径。

## 9. 官方参考

- [Kubernetes Scheduling Framework](https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/)
- [Resource Management for Pods and Containers](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)
- [Persistent Volumes](https://kubernetes.io/docs/concepts/storage/persistent-volumes/)
- [Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/)
- [NVIDIA GPU time-slicing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)
