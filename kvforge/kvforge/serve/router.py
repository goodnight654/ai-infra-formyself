"""Prefix-aware DP proxy service and KV control-plane endpoints."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kvforge.kv.policy_transaction import InFlightRequestRegistry
from kvforge.kv.policy_version import PolicyVersionManager, hash_weight_files
from kvforge.kv.prefix_router import (
    PrefixRouter,
    ReplicaState,
    RouterPolicy,
    RoutingDecision,
    RoutingWeights,
)
from kvforge.observability.prometheus import (
    parse_prometheus_samples,
    select_vllm_kv_metrics,
)
from kvforge.runtime.config import RuntimeConfig


HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


class RouterMetrics:
    def __init__(self) -> None:
        self.requests: Counter[tuple[str, str]] = Counter()
        self.errors: Counter[tuple[str, str]] = Counter()
        self.prefix_owner_hits: Counter[tuple[str, str]] = Counter()
        self.policy_updates = 0
        self.cache_resets = 0

    @staticmethod
    def _line(name: str, value: float, **labels: str) -> str:
        label_text = ""
        if labels:
            label_text = "{" + ",".join(
                f'{key}="{value}"' for key, value in sorted(labels.items())
            ) + "}"
        return f"{name}{label_text} {value}"

    def render(
        self,
        *,
        router: PrefixRouter,
        policy_version: int,
        backend_metrics: dict[str, dict[str, float]],
    ) -> str:
        lines = [
            "# HELP kvforge_policy_version Active policy version.",
            "# TYPE kvforge_policy_version gauge",
            self._line("kvforge_policy_version", policy_version),
            "# TYPE kvforge_router_requests_total counter",
        ]
        for (policy, replica), value in sorted(self.requests.items()):
            lines.append(self._line("kvforge_router_requests_total", value, policy=policy, replica=replica))
        for (policy, replica), value in sorted(self.errors.items()):
            lines.append(self._line("kvforge_router_errors_total", value, policy=policy, replica=replica))
        for (policy, replica), value in sorted(self.prefix_owner_hits.items()):
            lines.append(self._line("kvforge_prefix_owner_hits_total", value, policy=policy, replica=replica))
        lines.extend(
            [
                self._line("kvforge_policy_updates_total", self.policy_updates),
                self._line("kvforge_prefix_cache_resets_total", self.cache_resets),
                self._line("kvforge_prefix_owner_entries", router.prefix_owner_count),
            ]
        )
        for replica in router.replicas:
            labels = {"replica": replica.replica_id}
            lines.append(self._line("kvforge_router_queue_depth", replica.queue_depth, **labels))
            lines.append(self._line("kvforge_backend_kv_usage_ratio", replica.kv_usage, **labels))
            for name, value in sorted(backend_metrics.get(replica.replica_id, {}).items()):
                lines.append(self._line(f"kvforge_backend_{name}", value, **labels))
        return "\n".join(lines) + "\n"


class KVRouterService:
    def __init__(self, config: RuntimeConfig, backends: list[str], session: Any) -> None:
        self.config = config
        self.session = session
        replicas = [
            ReplicaState(replica_id=f"replica-{index}", endpoint=endpoint)
            for index, endpoint in enumerate(backends)
        ]
        self.router = PrefixRouter(
            replicas,
            policy=RouterPolicy(config.serve.router_policy),
            weights=RoutingWeights(
                prefix_affinity=config.serve.prefix_affinity_weight,
                queue=config.serve.queue_weight,
                kv_watermark=config.serve.kv_watermark_weight,
                request_cost=config.serve.request_cost_weight,
            ),
        )
        weight_files: list[Path] = []
        for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth"):
            weight_files.extend(config.model.path.glob(pattern))
        initial_weight_hash = hash_weight_files(weight_files)
        self.policy_manager = PolicyVersionManager(
            config.serve.policy_state_path,
            initial_weight_hash=initial_weight_hash,
        )
        self.inflight = InFlightRequestRegistry()
        self._policy_update_lock = asyncio.Lock()
        self.metrics = RouterMetrics()
        self.backend_metrics: dict[str, dict[str, float]] = {
            replica.replica_id: {} for replica in replicas
        }
        self.route_log_path = Path(config.serve.route_log_path)
        self.route_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _stable_tokens(self, body: dict[str, Any]) -> list[int]:
        limit = self.config.serve.stable_prefix_tokens
        prompt = body.get("prompt")
        if isinstance(prompt, list) and all(isinstance(token, int) for token in prompt):
            return [int(token) for token in prompt[:limit]]
        if isinstance(prompt, str):
            return list(prompt.encode("utf-8")[:limit])
        messages = body.get("messages")
        if isinstance(messages, list):
            stable_messages = [
                item for item in messages if isinstance(item, dict) and item.get("role") in {"system", "tool"}
            ]
            material = json.dumps(
                {"messages": stable_messages, "tools": body.get("tools")},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
            return list(material[:limit])
        material = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return list(material[:limit])

    def decide(self, body: dict[str, Any]) -> RoutingDecision:
        prefix_tokens = self._stable_tokens(body)
        route_key = self.policy_manager.route_key(prefix_tokens)
        prompt = body.get("prompt")
        prompt_len = len(prompt) if isinstance(prompt, (list, str)) else len(prefix_tokens)
        estimated_cost = float(prompt_len + int(body.get("max_tokens") or 0))
        decision = self.router.route(
            route_key=route_key,
            policy_version=self.policy_manager.state.policy_version,
            estimated_cost=estimated_cost,
        )
        key = (decision.policy, decision.replica_id)
        self.metrics.requests[key] += 1
        if decision.prefix_owner_hit:
            self.metrics.prefix_owner_hits[key] += 1
        return decision

    def log_decision(self, decision: RoutingDecision, status: int, error: str = "") -> None:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **decision.to_dict(),
            "upstream_status": status,
            "error": error,
        }
        with self.route_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    async def scrape_backends(self) -> dict[str, dict[str, float]]:
        async def scrape(replica: ReplicaState) -> tuple[str, dict[str, float]]:
            try:
                async with self.session.get(f"{replica.endpoint}/metrics") as response:
                    response.raise_for_status()
                    selected = select_vllm_kv_metrics(
                        parse_prometheus_samples(await response.text())
                    )
                    return replica.replica_id, selected
            except Exception:
                return replica.replica_id, self.backend_metrics.get(replica.replica_id, {})

        for replica_id, metrics in await asyncio.gather(
            *(scrape(replica) for replica in self.router.replicas)
        ):
            self.backend_metrics[replica_id] = metrics
            if "kv_usage" in metrics:
                self.router.set_kv_usage(replica_id, min(1.0, max(0.0, metrics["kv_usage"])))
        return self.backend_metrics

    async def monitor_backends(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.scrape_backends()
            try:
                await asyncio.wait_for(
                    stop.wait(),
                    timeout=self.config.serve.backend_metrics_interval_sec,
                )
            except TimeoutError:
                pass

    async def reset_prefix_cache(self) -> dict[str, int]:
        statuses: dict[str, int] = {}
        for replica in self.router.replicas:
            async with self.session.post(f"{replica.endpoint}/reset_prefix_cache") as response:
                statuses[replica.replica_id] = response.status
                if response.status >= 400:
                    raise RuntimeError(
                        f"reset_prefix_cache failed on {replica.replica_id}: HTTP {response.status}"
                    )
        self.router.clear_prefix_owners()
        self.metrics.cache_resets += 1
        return statuses

    async def update_policy(
        self,
        *,
        weight_hash: str,
        last_sync_step: int,
        reset_cache: bool,
        receiver_weight_hash: str | None = None,
        inflight_mode: str = "reject",
        inflight_timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        async with self._policy_update_lock:
            quiesce = None
            try:
                quiesce = await self.inflight.quiesce(
                    inflight_mode,
                    timeout_s=inflight_timeout_s,
                )
                if any(replica.queue_depth for replica in self.router.replicas):
                    raise RuntimeError(
                        "router queue accounting remained non-zero after in-flight quiesce"
                    )
                reset_status = await self.reset_prefix_cache() if reset_cache else None
                candidate = self.policy_manager.preview(
                    weight_hash=weight_hash,
                    last_sync_step=last_sync_step,
                )
                observed_hash = (
                    receiver_weight_hash
                    if receiver_weight_hash is not None
                    else weight_hash
                )
                state = self.policy_manager.commit(
                    candidate,
                    observed_weight_hash=observed_hash,
                )
                self.router.clear_prefix_owners()
                self.metrics.policy_updates += 1
                return {
                    "policy": state.to_dict(),
                    "prefix_reset_status": reset_status,
                    "inflight": quiesce.to_dict(),
                    "receiver_hash_verified": observed_hash == weight_hash,
                }
            finally:
                self.inflight.resume()

    def status(self) -> dict[str, Any]:
        totals = {
            name: sum(metrics.get(name, 0.0) for metrics in self.backend_metrics.values())
            for name in ("prefix_queries", "prefix_hits", "evictions")
        }
        totals["prefix_hit_rate"] = (
            totals["prefix_hits"] / totals["prefix_queries"]
            if totals["prefix_queries"]
            else 0.0
        )
        return {
            "status": "ok",
            "router_policy": self.router.policy.value,
            "policy": self.policy_manager.state.to_dict(),
            "replicas": self.router.snapshot(),
            "prefix_owner_entries": self.router.prefix_owner_count,
            "inflight": {
                "accepting": self.inflight.accepting,
                "active": self.inflight.active_count,
            },
            "backend_metrics": self.backend_metrics,
            "totals": totals,
        }
