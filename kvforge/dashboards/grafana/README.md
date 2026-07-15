# KVForge Grafana Dashboard

`kvforge-overview.json` 是可直接导入 Grafana 的在线监控面板。它查询 KVForge Router 暴露
的 `/metrics`，不是把最终 benchmark 数字写死成截图。

## 快速使用

1. 启动 DP Router，例如：

   ```bash
   cd /home/wenlong/llmads/infra-formyself/kvforge
   ../.venv-vllm/bin/python -m kvforge.cli.main serve \
     --config configs/serve/qwen_dp2_m2_prefix_affinity.yaml
   ```

2. 确认指标可读：

   ```bash
   curl --noproxy '*' http://127.0.0.1:8200/metrics | head
   ```

3. 让 Prometheus 每 5 秒抓取 `127.0.0.1:8200/metrics`。若使用本目录 provisioning，
   Prometheus URL 默认为 `http://prometheus:9090`；按实际容器/主机网络修改
   `provisioning/datasources/prometheus.yaml`。

4. 在 Grafana 选择 Dashboards → Import，上传 `kvforge-overview.json`；或把
   `provisioning/` 挂载到 Grafana provisioning 目录后重启 Grafana。

## 面板语义

- Policy Version 与 Cache Reset 用于核对在线 RL 更新边界；
- Router Requests/Errors 和 Queue Depth 用于发现热点；
- Backend KV Usage、Prefix Hit Rate 与 Prefix Owner Entries 用于判断局部性收益；
- vLLM Running/Waiting 用于判断 scheduler 是否排队。

若某面板显示 `No data`，先在 `/metrics` 中搜索同名 metric。不同 vLLM 版本可能改变
带冒号的原生 metric 名；KVForge 自有 `kvforge_*` 名称由本仓库代码控制。
