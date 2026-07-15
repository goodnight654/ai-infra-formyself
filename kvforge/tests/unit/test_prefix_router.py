from __future__ import annotations

from kvforge.kv.prefix_router import PrefixRouter, ReplicaState, RoutingWeights


def _replicas() -> list[ReplicaState]:
    return [
        ReplicaState("r0", "http://127.0.0.1:1"),
        ReplicaState("r1", "http://127.0.0.1:2"),
    ]


def test_round_robin_alternates() -> None:
    router = PrefixRouter(_replicas(), policy="round_robin")
    decisions = [
        router.route(route_key=str(index), policy_version=0, estimated_cost=10)
        for index in range(4)
    ]
    assert [decision.replica_id for decision in decisions] == ["r0", "r1", "r0", "r1"]


def test_least_queue_chooses_less_busy_replica() -> None:
    replicas = _replicas()
    replicas[0].queue_depth = 3
    router = PrefixRouter(replicas, policy="least_queue")
    assert router.route(route_key="x", policy_version=0, estimated_cost=1).replica_id == "r1"


def test_prefix_affinity_is_stable_and_exposes_all_score_terms() -> None:
    router = PrefixRouter(
        _replicas(),
        policy="prefix_affinity",
        weights=RoutingWeights(
            prefix_affinity=2.0,
            queue=0.2,
            kv_watermark=0.4,
            request_cost=0.1,
        ),
    )
    first = router.route(route_key="same-prefix", policy_version=7, estimated_cost=2080)
    router.complete(first.replica_id)
    second = router.route(route_key="same-prefix", policy_version=7, estimated_cost=2080)
    assert second.replica_id == first.replica_id
    assert second.prefix_owner_hit
    assert set(second.terms_by_replica[first.replica_id]) == {
        "prefix_affinity",
        "queue_penalty",
        "kv_watermark_penalty",
        "request_cost_penalty",
    }


def test_kv_watermark_can_move_unseen_prefix_off_full_replica() -> None:
    replicas = _replicas()
    replicas[0].kv_usage = 1.0
    router = PrefixRouter(
        replicas,
        policy="prefix_affinity",
        weights=RoutingWeights(prefix_affinity=1, queue=0, kv_watermark=10, request_cost=0),
    )
    assert router.route(route_key="new", policy_version=0, estimated_cost=1).replica_id == "r1"
