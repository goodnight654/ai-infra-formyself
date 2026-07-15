"""Round-robin, least-queue, and prefix-affinity routing policies."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable


class RouterPolicy(str, Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_QUEUE = "least_queue"
    PREFIX_AFFINITY = "prefix_affinity"


@dataclass
class ReplicaState:
    replica_id: str
    endpoint: str
    queue_depth: int = 0
    kv_usage: float = 0.0
    cost_multiplier: float = 1.0
    completed_requests: int = 0


@dataclass(frozen=True)
class RoutingWeights:
    prefix_affinity: float = 1.0
    queue: float = 0.20
    kv_watermark: float = 0.40
    request_cost: float = 0.10


@dataclass(frozen=True)
class RoutingDecision:
    replica_id: str
    endpoint: str
    policy: str
    route_key: str
    policy_version: int
    prefix_owner_hit: bool
    estimated_cost: float
    score: float
    score_by_replica: dict[str, float]
    terms_by_replica: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PrefixRouter:
    def __init__(
        self,
        replicas: Iterable[ReplicaState],
        *,
        policy: RouterPolicy | str,
        weights: RoutingWeights | None = None,
    ) -> None:
        self.replicas = list(replicas)
        if not self.replicas:
            raise ValueError("at least one replica is required")
        self.policy = RouterPolicy(policy)
        self.weights = weights or RoutingWeights()
        self._round_robin_index = 0
        self._prefix_owners: dict[str, str] = {}

    @property
    def prefix_owner_count(self) -> int:
        return len(self._prefix_owners)

    def clear_prefix_owners(self) -> None:
        self._prefix_owners.clear()

    def set_kv_usage(self, replica_id: str, usage: float) -> None:
        if not 0 <= usage <= 1:
            raise ValueError("KV usage must be between 0 and 1")
        self._replica(replica_id).kv_usage = usage

    def _replica(self, replica_id: str) -> ReplicaState:
        for replica in self.replicas:
            if replica.replica_id == replica_id:
                return replica
        raise KeyError(replica_id)

    def route(
        self,
        *,
        route_key: str,
        policy_version: int,
        estimated_cost: float,
    ) -> RoutingDecision:
        if estimated_cost < 0:
            raise ValueError("estimated_cost must be non-negative")
        owner = self._prefix_owners.get(route_key)
        scores: dict[str, float] = {}
        terms: dict[str, dict[str, float]] = {}
        max_queue = max(1, max(replica.queue_depth for replica in self.replicas))
        max_cost = max(1.0, estimated_cost)
        for replica in self.replicas:
            affinity = 1.0 if owner == replica.replica_id else 0.0
            queue_penalty = replica.queue_depth / max_queue
            cost_penalty = (estimated_cost / max_cost) * replica.cost_multiplier
            score = (
                self.weights.prefix_affinity * affinity
                - self.weights.queue * queue_penalty
                - self.weights.kv_watermark * replica.kv_usage
                - self.weights.request_cost * cost_penalty
            )
            scores[replica.replica_id] = score
            terms[replica.replica_id] = {
                "prefix_affinity": affinity,
                "queue_penalty": queue_penalty,
                "kv_watermark_penalty": replica.kv_usage,
                "request_cost_penalty": cost_penalty,
            }

        if self.policy is RouterPolicy.ROUND_ROBIN:
            selected = self.replicas[self._round_robin_index % len(self.replicas)]
            self._round_robin_index += 1
        elif self.policy is RouterPolicy.LEAST_QUEUE:
            selected = min(
                self.replicas,
                key=lambda replica: (
                    replica.queue_depth,
                    replica.kv_usage,
                    replica.completed_requests,
                    replica.replica_id,
                ),
            )
        else:
            # Deterministic tie-breaking keeps an unseen prefix stable even when
            # replica scores are equal.
            start = int(hashlib.sha256(route_key.encode("ascii")).hexdigest(), 16)
            ordered = self.replicas[start % len(self.replicas) :] + self.replicas[: start % len(self.replicas)]
            selected = max(ordered, key=lambda replica: scores[replica.replica_id])
            self._prefix_owners[route_key] = selected.replica_id

        owner_hit = owner == selected.replica_id
        selected.queue_depth += 1
        return RoutingDecision(
            replica_id=selected.replica_id,
            endpoint=selected.endpoint,
            policy=self.policy.value,
            route_key=route_key,
            policy_version=policy_version,
            prefix_owner_hit=owner_hit,
            estimated_cost=estimated_cost,
            score=scores[selected.replica_id],
            score_by_replica=scores,
            terms_by_replica=terms,
        )

    def complete(self, replica_id: str) -> None:
        replica = self._replica(replica_id)
        replica.queue_depth = max(0, replica.queue_depth - 1)
        replica.completed_requests += 1

    def snapshot(self) -> list[dict[str, Any]]:
        return [asdict(replica) for replica in self.replicas]
