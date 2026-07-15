# Kubernetes 集群验证教程：kubectl、kind/minikube、PVC、CNI、GPU 与故障演练

本文把仓库里的 Kubernetes 设计推进到真实 API 和运行时验证。目标不是“成功执行几条命令”，而是为以下能力留下可复核证据：

1. manifests 能通过目标 API Server 的 server-side dry-run；
2. PVC 能完成 Bind，Pod 能读写预期的共享数据；
3. CNI 真正执行 NetworkPolicy，而不只是接受 YAML；
4. GPU 由 device plugin 发布并被调度器按扩展资源分配；
5. Pod、镜像、存储、网络、节点和 GPU 插件故障都有可恢复演练。

> 安全边界：本教程默认在专用实验集群执行。对共享或生产集群进行 `drain`、停止节点、修改 CNI/GPU 配置前，必须获得集群管理员批准。

## 1. 选择实验环境

| 环境 | 适合验证 | 不能据此证明 |
| --- | --- | --- |
| kind | API 校验、调度、PDB、Pod/节点故障 | 生产 CSI、物理 GPU、生产网络性能 |
| minikube | 默认 StorageClass、多节点实验、可选 Calico、Linux Docker GPU 路径 | 生产级 RWX、生产 GPU 隔离与 HA |
| 目标集群 | 实际 CSI/CNI、跨节点 RWX、GPU/MIG/共享策略、节点故障 | 无；但必须控制影响范围 |

推荐顺序是：kind 或 minikube 验证命令和断言，再在目标集群做基础设施验收。

## 2. 安装 kubectl 并锁定 context

以下示例安装官方稳定版到用户目录：

```bash
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) ARCH=amd64 ;;
  aarch64) ARCH=arm64 ;;
  *) echo "unsupported architecture: $ARCH"; exit 1 ;;
esac

KUBECTL_VERSION="$(curl -L -s https://dl.k8s.io/release/stable.txt)"
curl -LO "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${ARCH}/kubectl"
curl -LO "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${ARCH}/kubectl.sha256"
echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check
install -m 0755 kubectl "$HOME/.local/bin/kubectl"
kubectl version --client
```

kubectl 只应与相差一个 minor 版本以内的 Kubernetes 控制面配合使用。开始前固定 context，避免误操作集群：

```bash
kubectl config get-contexts
kubectl config current-context
kubectl cluster-info
kubectl version
kubectl auth can-i create pods --namespace default

EXPECTED_CONTEXT=infra-lab
test "$(kubectl config current-context)" = "$EXPECTED_CONTEXT"
```

最后一条失败时立即停止，不要继续执行清理或故障命令。

## 3. 创建本地实验集群

### 3.1 kind：API、调度和故障演练

安装 kind（示例锁定 v0.32.0）：

```bash
KIND_VERSION=v0.32.0
curl -Lo kind "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-linux-amd64"
chmod +x kind
install kind "$HOME/.local/bin/kind"
kind version
```

创建一个三节点集群：

```bash
cat >/tmp/kind-infra-lab.yaml <<'EOF'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
  - role: worker
  - role: worker
EOF

KIND_EXPERIMENTAL_PROVIDER=podman kind create cluster \
  --name infra-lab \
  --config /tmp/kind-infra-lab.yaml \
  --wait 5m
kubectl config use-context kind-infra-lab
kubectl get nodes -o wide
```

kind 能自动探测 Docker、Podman 或 nerdctl。rootless Podman 需要额外的主机配置。kind 默认网络不能作为 NetworkPolicy enforcement 的验收证据；该测试应使用明确支持 NetworkPolicy 的 CNI。

### 3.2 minikube：StorageClass 和 Calico

```bash
curl -LO https://github.com/kubernetes/minikube/releases/latest/download/minikube-linux-amd64
install minikube-linux-amd64 "$HOME/.local/bin/minikube"

minikube config set rootless true
minikube start \
  --profile infra-lab \
  --driver=podman \
  --container-runtime=containerd \
  --nodes=2 \
  --cpus=4 \
  --memory=8192
kubectl config use-context infra-lab
```

Podman driver 当前属于实验性路径。若重点是 NetworkPolicy，可单独创建 Calico profile：

```bash
minikube start --profile infra-net --driver=podman \
  --container-runtime=containerd --cni=calico --nodes=2
```

minikube 的官方 NVIDIA GPU 教程要求 Linux、NVIDIA 驱动和 Docker driver：

```bash
minikube start --profile infra-gpu \
  --driver=docker --container-runtime=docker --gpus all
```

没有 Docker、驱动或可用 GPU 时，不要把普通 minikube 启动成功写成 GPU 验收通过。

### 3.3 目标集群：权限预检

```bash
kubectl auth can-i create namespaces
kubectl auth can-i create persistentvolumeclaims -n ai-infra-validation
kubectl auth can-i create networkpolicies.networking.k8s.io -n ai-infra-validation
kubectl auth can-i create poddisruptionbudgets.policy -n ai-infra-validation
kubectl get nodes
kubectl get storageclass
```

权限不足时，请管理员提供专用 namespace 和最小 RBAC，不要直接申请 cluster-admin。

## 4. Server-side dry-run

三层校验各自解决不同问题：

- 仓库校验器检查项目约定和跨文件策略；
- `--dry-run=client` 检查本地解析；
- `--dry-run=server` 把请求交给 API Server 做准入、默认值和 schema 校验，但不持久化。

先执行本仓库校验：

```bash
cd /home/wenlong/llmads/infra-formyself
python orchestration/validate_manifests.py \
  --root orchestration/k8s \
  --output benchmarks/k8s_manifest_validation.json
```

创建隔离 namespace，再验证可直接提交的 API 对象：

```bash
kubectl create namespace ai-infra-validation --dry-run=client -o yaml | kubectl apply -f -

for file in \
  orchestration/k8s/base/namespace-policy.yaml \
  orchestration/k8s/images/prepull-daemonset.yaml \
  orchestration/k8s/network/network-policies.yaml \
  orchestration/k8s/storage/shared-cache-pvc.yaml \
  orchestration/k8s/workloads/batch-jobs.yaml \
  orchestration/k8s/workloads/inference.yaml
do
  echo "validating $file"
  sed \
    -e 's/name: ai-infra$/name: ai-infra-validation/' \
    -e 's/namespace: ai-infra$/namespace: ai-infra-validation/' "$file" | \
    kubectl apply --dry-run=server --validate=strict \
      --field-manager=infra-validation -f -
done
```

不要把以下文件放进普通 workload 循环：

- `scheduler/kube-scheduler-config.yaml` 是 kube-scheduler component config，不是常规 namespaced API 对象；
- `gpu/nvidia-time-slicing-config.yaml` 依赖 GPU Operator 已安装的集群约定，应按 Operator 流程验证。

查看服务端默认值和变更：

```bash
kubectl apply --dry-run=server -f orchestration/k8s/workloads/inference.yaml -o yaml
kubectl diff --server-side -f orchestration/k8s/workloads/inference.yaml
```

`kubectl diff` 返回码 1 通常表示“存在差异”，不是命令崩溃；返回码大于 1 才按错误处理。

常见失败及含义：

| 错误 | 优先检查 |
| --- | --- |
| `no matches for kind` | CRD/Operator 未安装或 apiVersion 不匹配 |
| `unknown field` | strict schema 校验发现拼写或版本漂移 |
| `forbidden` | RBAC 或准入策略拒绝 |
| `denied the request` | ValidatingAdmissionPolicy/webhook/安全策略 |
| webhook timeout | 准入 webhook 服务、DNS 或网络异常 |

## 5. PVC Bind 和数据路径

### 5.1 本地 RWO 基线

先看默认 StorageClass：

```bash
kubectl get storageclass
kubectl get storageclass -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.annotations.storageclass\.kubernetes\.io/is-default-class}{"\t"}{.volumeBindingMode}{"\n"}{end}'
```

创建 PVC 和写入 Pod：

```bash
kubectl create namespace storage-lab
kubectl apply -n storage-lab -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: local-rwo
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 1Gi
---
apiVersion: v1
kind: Pod
metadata:
  name: pvc-writer
spec:
  containers:
    - name: writer
      image: busybox:1.36
      command: [sh, -c, 'date > /data/probe.txt; sleep 3600']
      volumeMounts:
        - name: data
          mountPath: /data
  volumes:
    - name: data
      persistentVolumeClaim:
        claimName: local-rwo
EOF

kubectl wait -n storage-lab --for=jsonpath='{.status.phase}'=Bound pvc/local-rwo --timeout=180s
kubectl wait -n storage-lab --for=condition=Ready pod/pvc-writer --timeout=180s
kubectl exec -n storage-lab pvc-writer -- cat /data/probe.txt
kubectl describe pvc -n storage-lab local-rwo
```

若 StorageClass 使用 `WaitForFirstConsumer`，PVC 在 Pod 创建前保持 Pending 是预期行为。

### 5.2 目标集群 RWX 验收

把 `<RWX_STORAGE_CLASS>` 替换为真实 CSI StorageClass：

```bash
kubectl create namespace rwx-lab
kubectl apply -n rwx-lab -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: shared-rwx
spec:
  storageClassName: <RWX_STORAGE_CLASS>
  accessModes: [ReadWriteMany]
  resources:
    requests:
      storage: 1Gi
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rwx-reader
spec:
  replicas: 2
  selector:
    matchLabels: {app: rwx-reader}
  template:
    metadata:
      labels: {app: rwx-reader}
    spec:
      topologySpreadConstraints:
        - maxSkew: 1
          topologyKey: kubernetes.io/hostname
          whenUnsatisfiable: DoNotSchedule
          labelSelector:
            matchLabels: {app: rwx-reader}
      containers:
        - name: reader
          image: busybox:1.36
          command: [sh, -c, 'sleep 3600']
          volumeMounts:
            - {name: shared, mountPath: /shared}
      volumes:
        - name: shared
          persistentVolumeClaim: {claimName: shared-rwx}
EOF

kubectl wait -n rwx-lab --for=jsonpath='{.status.phase}'=Bound pvc/shared-rwx --timeout=300s
kubectl rollout status -n rwx-lab deploy/rwx-reader --timeout=300s
kubectl get pods -n rwx-lab -l app=rwx-reader -o wide
PODS=($(kubectl get pods -n rwx-lab -l app=rwx-reader -o jsonpath='{.items[*].metadata.name}'))
kubectl exec -n rwx-lab "${PODS[0]}" -- sh -c 'hostname > /shared/cross-node.txt'
kubectl exec -n rwx-lab "${PODS[1]}" -- cat /shared/cross-node.txt
```

只有两个 Pod 位于不同节点且第二个 Pod 能读到第一个 Pod 写入的数据，才能证明跨节点 RWX 数据路径可用。

## 6. CNI NetworkPolicy enforcement

创建服务和两类客户端：

```bash
kubectl create namespace netpol-lab
kubectl create deployment web -n netpol-lab --image=nginx:1.27 --replicas=2
kubectl expose deployment web -n netpol-lab --port=80
kubectl run allowed -n netpol-lab --image=busybox:1.36 --labels=access=allowed -- sleep 3600
kubectl run denied -n netpol-lab --image=busybox:1.36 --labels=access=denied -- sleep 3600
kubectl wait -n netpol-lab --for=condition=Ready pod/allowed pod/denied --timeout=180s

# 基线：策略前两者都应成功
kubectl exec -n netpol-lab allowed -- wget -qO- --timeout=3 http://web
kubectl exec -n netpol-lab denied -- wget -qO- --timeout=3 http://web
```

应用只允许 `access=allowed` 的 ingress 策略：

```bash
kubectl apply -n netpol-lab -f - <<'EOF'
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: web-allow-labelled
spec:
  podSelector:
    matchLabels:
      app: web
  policyTypes: [Ingress]
  ingress:
    - from:
        - podSelector:
            matchLabels:
              access: allowed
      ports:
        - {protocol: TCP, port: 80}
EOF

# 正断言：必须成功
kubectl exec -n netpol-lab allowed -- wget -qO- --timeout=3 http://web

# 负断言：必须失败；若成功则 enforcement 未通过
if kubectl exec -n netpol-lab denied -- wget -qO- --timeout=3 http://web; then
  echo 'FAIL: denied client still reached web'
  exit 1
else
  echo 'PASS: denied client was blocked'
fi
```

API Server 接受 NetworkPolicy 不代表 CNI 会执行它。若负断言意外成功，检查 CNI 类型、CNI agent 日志、namespace/pod label 和策略 selector。

## 7. GPU allocation

### 7.1 确认 GPU 已发布

```bash
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu
kubectl get pods -A | grep -E 'nvidia|gpu-operator|device-plugin'
kubectl describe node <GPU_NODE> | sed -n '/Allocatable:/,/System Info:/p'
```

物理 GPU 必须先由厂商 device plugin 注册为扩展资源，例如 `nvidia.com/gpu`。若 GPU Operator 已部署，还应检查其 validator 和 device-plugin Pod。

### 7.2 单卡 Pod

```bash
kubectl create namespace gpu-lab
kubectl apply -n gpu-lab -f - <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: gpu-smoke
spec:
  restartPolicy: Never
  containers:
    - name: cuda
      image: nvidia/cuda:12.9.1-base-ubuntu22.04
      command: [bash, -lc, 'nvidia-smi && sleep 20']
      resources:
        requests:
          nvidia.com/gpu: "1"
        limits:
          nvidia.com/gpu: "1"
EOF

kubectl wait -n gpu-lab --for=condition=Ready pod/gpu-smoke --timeout=300s
kubectl logs -n gpu-lab gpu-smoke
kubectl get pod -n gpu-lab gpu-smoke -o wide
```

GPU 是整数扩展资源。若同时填写 request 和 limit，两者必须相等；只写 limit 时 Kubernetes 会把它作为 request。

### 7.3 超容量负断言

找出一个 GPU 节点的 allocatable 数量，并创建数量加一的长驻 Pod：

```bash
GPU_NODE=<GPU_NODE>
COUNT=$(kubectl get node "$GPU_NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')

for i in $(seq 1 $((COUNT + 1)))
do
  sed -e "s/gpu-hold/gpu-hold-${i}/" -e "s/<GPU_NODE>/${GPU_NODE}/" <<'EOF' | \
    kubectl apply -n gpu-lab -f -
apiVersion: v1
kind: Pod
metadata:
  name: gpu-hold
spec:
  nodeSelector:
    kubernetes.io/hostname: <GPU_NODE>
  containers:
    - name: hold
      image: nvidia/cuda:12.9.1-base-ubuntu22.04
      command: [bash, -lc, 'sleep 3600']
      resources:
        limits:
          nvidia.com/gpu: "1"
EOF
done

kubectl get pods -n gpu-lab -o wide
kubectl get events -n gpu-lab --sort-by=.lastTimestamp | tail -20
```

最后一个 Pod 应保持 Pending，并出现 `Insufficient nvidia.com/gpu`。如果启用了 time-slicing，allocatable 表示可调度副本数，不等于物理 GPU 数量；MIG 则可能发布不同资源名。

## 8. 故障演练

每次演练记录：开始时间、注入命令、观测命令、预期、实际恢复时间和回滚命令。

```bash
EVIDENCE="evidence/k8s-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EVIDENCE"
kubectl get nodes -o wide >"$EVIDENCE/nodes-before.txt"
kubectl get events -A --sort-by=.lastTimestamp >"$EVIDENCE/events-before.txt"
```

### 8.1 Pod 自愈

```bash
kubectl create deployment recovery-web -n ai-infra-validation --image=nginx:1.27 --replicas=2
kubectl rollout status -n ai-infra-validation deploy/recovery-web
kubectl delete pod -n ai-infra-validation -l app=recovery-web --wait=false
kubectl get pods -n ai-infra-validation -l app=recovery-web -w
```

通过条件：副本数恢复到 2，且业务就绪时间被记录。

### 8.2 ImagePullBackOff 与回滚

```bash
kubectl set image -n ai-infra-validation deploy/recovery-web nginx=invalid.example/not-found:v0
kubectl get pods -n ai-infra-validation -w
kubectl describe pod -n ai-infra-validation -l app=recovery-web
kubectl rollout undo -n ai-infra-validation deploy/recovery-web
kubectl rollout status -n ai-infra-validation deploy/recovery-web
```

### 8.3 PVC Pending

创建一个引用不存在 StorageClass 的 PVC，确认事件信息，然后删除：

```bash
kubectl apply -n storage-lab -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: intentionally-pending}
spec:
  storageClassName: class-does-not-exist
  accessModes: [ReadWriteOnce]
  resources:
    requests: {storage: 1Gi}
EOF
kubectl describe pvc -n storage-lab intentionally-pending
kubectl delete pvc -n storage-lab intentionally-pending
```

### 8.4 NetworkPolicy 全拒绝与恢复

```bash
kubectl apply -n netpol-lab -f - <<'EOF'
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: deny-all-egress}
spec:
  podSelector: {}
  policyTypes: [Egress]
EOF
kubectl exec -n netpol-lab allowed -- nslookup kubernetes.default || true
kubectl delete networkpolicy -n netpol-lab deny-all-egress
kubectl exec -n netpol-lab allowed -- nslookup kubernetes.default
```

### 8.5 cordon、drain 和 PDB

先为三副本工作负载创建 `minAvailable: 2` 的 PDB，再演练一个 worker：

```bash
kubectl scale -n ai-infra-validation deploy/recovery-web --replicas=3
kubectl create poddisruptionbudget recovery-web \
  -n ai-infra-validation --selector=app=recovery-web --min-available=2

NODE=<DEDICATED_WORKER_NODE>
trap 'kubectl uncordon "$NODE" >/dev/null 2>&1 || true' EXIT
kubectl cordon "$NODE"
kubectl drain "$NODE" --ignore-daemonsets --delete-emptydir-data --timeout=5m
kubectl get pods -n ai-infra-validation -o wide
kubectl uncordon "$NODE"
trap - EXIT
```

不要在首轮演练中加入 `--force` 或 `--disable-eviction`。drain 应通过 eviction API 尊重 PDB。

### 8.6 kind 节点硬故障

仅限本地 kind：

```bash
podman stop infra-lab-worker
kubectl get nodes -w
kubectl get pods -A -o wide
podman start infra-lab-worker
kubectl wait --for=condition=Ready node/infra-lab-worker --timeout=5m
```

### 8.7 GPU device plugin 故障

仅限专用 GPU 实验集群：删除一个 device-plugin Pod，观察 DaemonSet 重建和节点 allocatable 是否恢复。不要把卸载驱动、重置 MIG 或重启生产 GPU 节点作为第一次演练。

```bash
kubectl get daemonset -A | grep -i device-plugin
kubectl get pods -A -o wide | grep -i device-plugin
kubectl delete pod -n <PLUGIN_NAMESPACE> <PLUGIN_POD>
kubectl rollout status daemonset/<PLUGIN_DAEMONSET> -n <PLUGIN_NAMESPACE>
kubectl get node <GPU_NODE> -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'
```

## 9. 验收清单

| 能力 | 通过标准 | 关键证据 |
| --- | --- | --- |
| API | server-side dry-run 全部成功 | 命令输出、API 版本、context |
| PVC | Bound 且数据可读 | PVC/PV、事件、读写输出 |
| RWX | 不同节点 Pod 共享同一文件 | Pod 节点分布、读写输出 |
| CNI | allowed 成功、denied 失败 | 正反请求和 CNI 信息 |
| GPU | `nvidia-smi` 成功 | Pod 日志、节点 allocatable |
| GPU 容量 | 超容量 Pod Pending | scheduler event |
| Pod 故障 | 副本自动恢复 | 恢复耗时和 rollout 状态 |
| 节点故障 | PDB 生效、工作负载恢复 | drain 输出和 Pod 迁移 |
| 插件故障 | device plugin 自动恢复 | DaemonSet、allocatable 前后值 |

## 10. 清理

```bash
kubectl delete namespace ai-infra-validation storage-lab rwx-lab netpol-lab gpu-lab --ignore-not-found
kind delete cluster --name infra-lab
minikube delete --profile infra-lab
minikube delete --profile infra-net
minikube delete --profile infra-gpu
```

在目标集群中只删除本教程创建的 namespace；清理前先确认 context。

## 11. 官方参考

- [Install kubectl on Linux](https://kubernetes.io/docs/tasks/tools/install-kubectl-linux/)
- [kind Quick Start](https://kind.sigs.k8s.io/docs/user/quick-start/)
- [minikube Get Started](https://minikube.sigs.k8s.io/docs/start/)
- [minikube Podman driver](https://minikube.sigs.k8s.io/docs/drivers/podman/)
- [Kubernetes API dry-run](https://kubernetes.io/docs/reference/using-api/api-concepts/#dry-run)
- [Persistent Volumes tutorial](https://kubernetes.io/docs/tutorials/configuration/configure-persistent-volume-storage/)
- [Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/)
- [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
- [Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)
- [Safely Drain a Node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/)
- [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html)
