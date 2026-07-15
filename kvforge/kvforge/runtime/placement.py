"""Hardware-aware explicit and automatic serving placement decisions."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class PlacementDecision:
    mode: str
    replicas: int
    tensor_parallel_size: int
    gpu_assignments: tuple[tuple[int, ...], ...]
    reason: str
    automatic: bool = False
    objective: str = "explicit"
    interconnect: str = "not_evaluated"
    required_kv_tokens: int = 0
    candidate_memory: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AutoPlacementProfile:
    gpu_count: int
    per_gpu_memory_bytes: int
    model_weight_bytes: int
    kv_bytes_per_token: int
    input_tokens: int
    output_tokens: int
    concurrency: int
    objective: str = "throughput"
    gpu_memory_utilization: float = 0.90
    interconnect: str = "unknown"
    model_overhead_factor: float = 1.15
    tp_workspace_bytes: int = 2 * 1024**3

    @property
    def required_kv_tokens(self) -> int:
        return self.concurrency * (self.input_tokens + self.output_tokens)

    @classmethod
    def from_artifacts(
        cls,
        hardware_manifest: dict[str, Any] | Path,
        model_manifest: dict[str, Any] | Path,
        *,
        input_tokens: int,
        output_tokens: int,
        concurrency: int,
        objective: str = "throughput",
        gpu_memory_utilization: float = 0.90,
    ) -> "AutoPlacementProfile":
        hardware = _read_json(hardware_manifest)
        model = _read_json(model_manifest)
        gpu_count = int(hardware.get("summary", {}).get("gpu_count") or 0)
        query = (
            hardware.get("commands", {})
            .get("gpu_query", {})
            .get("stdout", "")
        )
        memory_values: list[int] = []
        for row in csv.reader(io.StringIO(str(query))):
            if len(row) >= 5:
                try:
                    memory_values.append(int(float(row[4].strip())) * 1024**2)
                except ValueError:
                    continue
        if gpu_count <= 0 or len(memory_values) < gpu_count:
            raise ValueError("hardware manifest lacks a complete GPU memory inventory")
        topology = str(
            hardware.get("commands", {})
            .get("gpu_topology", {})
            .get("stdout", "")
        )
        topology = re.sub(r"\x1b\[[0-9;]*m", "", topology)
        if re.search(r"\bNV\d+\b", topology):
            interconnect = "nvlink"
        elif any(name in topology for name in ("PHB", "PXB", "PIX", "SYS", "NODE")):
            interconnect = "pcie"
        else:
            interconnect = "unknown"
        weight_bytes = int(model.get("weight_bytes_on_disk") or 0)
        kv_bytes = int(model.get("kv_estimate", {}).get("bytes_per_token") or 0)
        if weight_bytes <= 0 or kv_bytes <= 0:
            raise ValueError("model manifest lacks weight bytes or KV bytes per token")
        return cls(
            gpu_count=gpu_count,
            per_gpu_memory_bytes=min(memory_values[:gpu_count]),
            model_weight_bytes=weight_bytes,
            kv_bytes_per_token=kv_bytes,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            objective=objective,
            gpu_memory_utilization=gpu_memory_utilization,
            interconnect=interconnect,
        )


def _read_json(value: dict[str, Any] | Path) -> dict[str, Any]:
    if isinstance(value, Path):
        return json.loads(value.read_text(encoding="utf-8"))
    return value


def recommend_placement(profile: AutoPlacementProfile) -> PlacementDecision:
    """Choose Single, DP, or TP from capacity, objective, and topology.

    This decision is intentionally conservative: TP is used as a capacity
    mechanism when one replica cannot fit, not as an assumed speedup.
    """

    if profile.gpu_count <= 0 or profile.per_gpu_memory_bytes <= 0:
        raise ValueError("automatic placement requires at least one usable GPU")
    if profile.model_weight_bytes <= 0 or profile.kv_bytes_per_token <= 0:
        raise ValueError("model weight and KV sizes must be positive")
    if profile.input_tokens <= 0 or profile.output_tokens <= 0 or profile.concurrency <= 0:
        raise ValueError("workload token lengths and concurrency must be positive")
    if profile.objective not in {"throughput", "latency", "capacity"}:
        raise ValueError("unsupported automatic placement objective")
    if not 0 < profile.gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")

    available = int(profile.per_gpu_memory_bytes * profile.gpu_memory_utilization)
    weights = int(profile.model_weight_bytes * profile.model_overhead_factor)
    kv = profile.required_kv_tokens * profile.kv_bytes_per_token
    single_required = weights + kv
    tp_required = (
        (weights + profile.gpu_count - 1) // profile.gpu_count
        + (kv + profile.gpu_count - 1) // profile.gpu_count
        + profile.tp_workspace_bytes
    )
    single_fits = single_required <= available
    tp_fits = profile.gpu_count >= 2 and tp_required <= available
    candidates = (
        {
            "mode": "single",
            "supported": True,
            "fits": single_fits,
            "required_bytes_per_gpu": single_required,
            "available_bytes_per_gpu": available,
        },
        {
            "mode": "dp",
            "supported": profile.gpu_count >= 2,
            "fits": single_fits and profile.gpu_count >= 2,
            "required_bytes_per_gpu": single_required,
            "available_bytes_per_gpu": available,
        },
        {
            "mode": "tp",
            "supported": profile.gpu_count >= 2,
            "fits": tp_fits,
            "required_bytes_per_gpu": tp_required,
            "available_bytes_per_gpu": available,
        },
    )
    common = {
        "automatic": True,
        "objective": profile.objective,
        "interconnect": profile.interconnect,
        "required_kv_tokens": profile.required_kv_tokens,
        "candidate_memory": candidates,
    }
    if single_fits:
        if profile.objective == "throughput" and profile.gpu_count >= 2 and profile.concurrency >= 2:
            return PlacementDecision(
                mode="dp",
                replicas=profile.gpu_count,
                tensor_parallel_size=1,
                gpu_assignments=tuple((index,) for index in range(profile.gpu_count)),
                reason=(
                    "one replica fits per GPU and concurrent throughput is the objective; "
                    f"independent replicas avoid per-layer {profile.interconnect} communication"
                ),
                **common,
            )
        return PlacementDecision(
            mode="single",
            replicas=1,
            tensor_parallel_size=1,
            gpu_assignments=((0,),),
            reason="the workload fits one GPU and does not require replica throughput",
            **common,
        )
    if tp_fits:
        return PlacementDecision(
            mode="tp",
            replicas=1,
            tensor_parallel_size=profile.gpu_count,
            gpu_assignments=(tuple(range(profile.gpu_count)),),
            reason="one replica exceeds per-GPU capacity; tensor parallelism is required to fit",
            **common,
        )
    raise RuntimeError(
        "workload does not fit single, DP, or all-GPU TP under the configured memory budget"
    )


def resolve_auto_placement(config: RuntimeConfig) -> tuple[RuntimeConfig, PlacementDecision]:
    if config.serve.parallel_mode != "auto":
        return config, decide_placement(config)
    serve = config.serve
    assert serve.auto_hardware_manifest is not None
    assert serve.auto_model_manifest is not None
    profile = AutoPlacementProfile.from_artifacts(
        serve.auto_hardware_manifest,
        serve.auto_model_manifest,
        input_tokens=serve.auto_input_tokens,
        output_tokens=serve.auto_output_tokens,
        concurrency=serve.auto_concurrency,
        objective=serve.auto_objective,
        gpu_memory_utilization=serve.gpu_memory_utilization,
    )
    decision = recommend_placement(profile)
    devices = serve.cuda_devices[: profile.gpu_count]
    if decision.mode == "single":
        resolved = replace(
            serve,
            parallel_mode="single",
            tensor_parallel_size=1,
            data_parallel_size=1,
            cuda_devices=(devices[0],),
            replica_ports=(),
        )
    elif decision.mode == "tp":
        resolved = replace(
            serve,
            parallel_mode="tp",
            tensor_parallel_size=decision.tensor_parallel_size,
            data_parallel_size=1,
            cuda_devices=devices[: decision.tensor_parallel_size],
            replica_ports=(),
        )
    else:
        ports = serve.replica_ports or tuple(
            serve.port + index + 1 for index in range(decision.replicas)
        )
        if len(ports) < decision.replicas:
            raise ValueError("auto DP placement requires one replica port per GPU")
        resolved = replace(
            serve,
            parallel_mode="dp",
            tensor_parallel_size=1,
            data_parallel_size=decision.replicas,
            cuda_devices=devices[: decision.replicas],
            replica_ports=ports[: decision.replicas],
        )
    return replace(config, serve=resolved), decision


def decide_placement(config: RuntimeConfig) -> PlacementDecision:
    serve = config.serve
    if serve.parallel_mode == "auto":
        return resolve_auto_placement(config)[1]
    if serve.parallel_mode == "single":
        return PlacementDecision(
            mode="single",
            replicas=1,
            tensor_parallel_size=1,
            gpu_assignments=((serve.cuda_devices[0],),),
            reason="explicit single-replica configuration",
        )
    if serve.parallel_mode == "tp":
        devices = tuple(serve.cuda_devices[: serve.tensor_parallel_size])
        return PlacementDecision(
            mode="tp",
            replicas=1,
            tensor_parallel_size=serve.tensor_parallel_size,
            gpu_assignments=(devices,),
            reason="model or experiment explicitly requests tensor parallelism",
        )
    return PlacementDecision(
        mode="dp",
        replicas=serve.data_parallel_size,
        tensor_parallel_size=1,
        gpu_assignments=tuple((device,) for device in serve.cuda_devices),
        reason="independent replicas avoid layer-wise TP communication",
    )
