# Stage 9：Kubernetes AI 资源编排与调度报告

## 结论

仓库新增了一条可执行的 Kubernetes AI Infra 学习主线，覆盖 CPU/GPU、共享存储、网络、镜像、优先级、拓扑和调度策略。当前环境没有 Kubernetes CLI/集群，因此验收分为两层：本地算法/策略已验证；真实 kube-apiserver、CSI、CNI、GPU Operator 行为保持待集群验证。

## 交付物

- 调度核心：`orchestration/resource_scheduler.py`
- 两个场景：`mixed_ai_cluster.json`、`strategy_tradeoff.json`
- Kubernetes manifests：16 个 API 对象
- 静态策略门禁：`orchestration/validate_manifests.py`
- 策略实验：`scripts/run_k8s_scheduler_experiments.py`
- 测试：scheduler、manifest、experiment 三组
- 教程：`docs/kubernetes_resource_orchestration_tutorial.md`

## 本地实测

复杂混合场景共 4 个 workload：3 个成功调度，1 个因多维容量不足保持 unschedulable。放置符合预期：在线推理命中已有 vLLM 镜像的 `gpu-01`，分布式训练命中 trainer 镜像和高速网络的 `gpu-02`，CPU 预处理保留 GPU 节点并进入 `cpu-01`。

| 策略 | scheduled | placement nodes | max node CPU | CPU stdev | image hits | largest free CPU block |
|---|---:|---:|---:|---:|---:|---:|
| balanced | 3 | 1 | 100% | 0.425 | 3 | 16,000m |
| binpack | 3 | 1 | 100% | 0.425 | 3 | 16,000m |
| spread | 3 | 2 | 75% | 0.236 | 2 | 12,000m |

策略没有改变总资源使用量，但改变了碎片、热点、故障域和镜像冷启动。binpack 保留更大的连续空闲块；spread 降低单节点热点；balanced 在本场景被镜像局部性拉向集中放置。这说明权重必须结合 workload 回放，而不是凭直觉调整。

Manifest policy gate 解析 16 个对象：ResourceQuota、LimitRange、PriorityClass、PVC、Deployment/Jobs、Service/PDB、NetworkPolicy、image pre-pull、scheduler config 和 NVIDIA time-slicing config；结果 `errors=0, warnings=0`。

## 设计判断

- 硬约束与软偏好分离：容量/标签/存储必须 Filter，镜像和碎片属于 Score。
- CPU-only workload 明确保护 GPU 节点，避免昂贵 accelerator 被普通任务占位。
- GPU 只使用整数设备资源；time-slicing 不冒充显存隔离。
- 网络带宽标签是能力分层，不是带宽保证；真实保证依赖 CNI/device plugin/QoS。
- RWX PVC 依赖真实 CSI provisioner；manifest 不等于存储系统已经存在。
- 自定义 scheduler profile 需要独立 scheduler 部署和 `schedulerName`，不把配置文件误当普通资源应用。

## 未完成的真实集群验收

当前机器检测到 Podman，但未检测到 `kubectl`、kind、minikube、helm，也没有目标 Kubernetes control plane。因此未执行 server-side dry-run、Pod scheduling、PVC binding、NetworkPolicy enforcement、GPU allocation、image pull 和故障演练。具体命令和验收条件已写入教程，获得集群后应按顺序执行并把实际 events/metrics 加入本报告。
