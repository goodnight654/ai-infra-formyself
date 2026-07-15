"""SLO-constrained KV/serving configuration search with failure evidence."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class KVAutoTuneCandidate:
    candidate_id: str
    gpu_memory_utilization: float
    max_num_seqs: int
    max_num_batched_tokens: int
    block_size: int
    kv_cache_dtype: str
    chunked_prefill: bool
    prefix_caching: bool

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1)")
        if self.max_num_seqs <= 0 or self.max_num_batched_tokens <= 0:
            raise ValueError("sequence and token limits must be positive")
        if self.block_size not in {8, 16, 32, 64, 128}:
            raise ValueError("unsupported block_size")
        if not self.kv_cache_dtype:
            raise ValueError("kv_cache_dtype must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVAutoTuneConstraints:
    p95_ttft_ms: float
    p95_itl_ms: float
    p95_e2e_ms: float
    require_zero_errors: bool = True
    require_zero_oom: bool = True

    def __post_init__(self) -> None:
        if min(self.p95_ttft_ms, self.p95_itl_ms, self.p95_e2e_ms) <= 0:
            raise ValueError("SLO limits must be positive")


@dataclass(frozen=True)
class KVAutoTuneResult:
    records: tuple[dict[str, Any], ...]
    selected: dict[str, Any] | None
    constraints: KVAutoTuneConstraints

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "constraints": asdict(self.constraints),
            "candidate_count": len(self.records),
            "feasible_count": sum(bool(row["feasible"]) for row in self.records),
            "selected": self.selected,
            "records": list(self.records),
        }


Evaluator = Callable[[KVAutoTuneCandidate], Mapping[str, Any]]


def build_candidate_grid(
    *,
    gpu_memory_utilization: Iterable[float],
    max_num_seqs: Iterable[int],
    max_num_batched_tokens: Iterable[int],
    block_size: Iterable[int],
    kv_cache_dtype: Iterable[str],
    chunked_prefill: Iterable[bool],
    prefix_caching: Iterable[bool],
) -> list[KVAutoTuneCandidate]:
    axes = (
        tuple(gpu_memory_utilization),
        tuple(max_num_seqs),
        tuple(max_num_batched_tokens),
        tuple(block_size),
        tuple(kv_cache_dtype),
        tuple(chunked_prefill),
        tuple(prefix_caching),
    )
    if any(not values for values in axes):
        raise ValueError("every tuning axis must contain at least one value")
    candidates: list[KVAutoTuneCandidate] = []
    seen: set[tuple[Any, ...]] = set()
    for index, values in enumerate(itertools.product(*axes)):
        if values in seen:
            continue
        seen.add(values)
        candidates.append(
            KVAutoTuneCandidate(
                candidate_id=f"kv-{index:04d}",
                gpu_memory_utilization=float(values[0]),
                max_num_seqs=int(values[1]),
                max_num_batched_tokens=int(values[2]),
                block_size=int(values[3]),
                kv_cache_dtype=str(values[4]),
                chunked_prefill=bool(values[5]),
                prefix_caching=bool(values[6]),
            )
        )
    return candidates


def apply_candidate(config: RuntimeConfig, candidate: KVAutoTuneCandidate) -> RuntimeConfig:
    serve = replace(
        config.serve,
        gpu_memory_utilization=candidate.gpu_memory_utilization,
        max_num_seqs=candidate.max_num_seqs,
        max_num_batched_tokens=candidate.max_num_batched_tokens,
        block_size=candidate.block_size,
        kv_cache_dtype=candidate.kv_cache_dtype,
        enable_chunked_prefill=candidate.chunked_prefill,
        enable_prefix_caching=candidate.prefix_caching,
    )
    return replace(config, name=f"{config.name}-{candidate.candidate_id}", serve=serve)


class KVAutoTuner:
    """Evaluate every candidate and maximize Goodput under explicit SLOs."""

    def __init__(
        self,
        constraints: KVAutoTuneConstraints,
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.constraints = constraints
        self.provenance = dict(provenance or {})

    @staticmethod
    def _is_finite(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def _record(
        self,
        candidate: KVAutoTuneCandidate,
        observation: Mapping[str, Any],
    ) -> dict[str, Any]:
        error = str(observation.get("error") or "")
        status = str(observation.get("status") or "ok")
        failed = int(observation.get("failed_requests") or 0)
        oom = int(observation.get("oom_count") or 0)
        if "out of memory" in error.lower() or "cuda oom" in error.lower():
            oom = max(1, oom)
            status = "oom"
        rejections: list[str] = []
        metrics = {
            "p95_ttft_ms": observation.get("p95_ttft_ms"),
            "p95_itl_ms": observation.get("p95_itl_ms"),
            "p95_e2e_ms": observation.get("p95_e2e_ms"),
            "goodput_requests_per_s": observation.get("goodput_requests_per_s"),
            "total_tokens_per_s": observation.get("total_tokens_per_s"),
        }
        if status != "ok":
            rejections.append(f"status={status}")
        if self.constraints.require_zero_errors and failed:
            rejections.append(f"failed_requests={failed}")
        if self.constraints.require_zero_oom and oom:
            rejections.append(f"oom_count={oom}")
        for name, limit in (
            ("p95_ttft_ms", self.constraints.p95_ttft_ms),
            ("p95_itl_ms", self.constraints.p95_itl_ms),
            ("p95_e2e_ms", self.constraints.p95_e2e_ms),
        ):
            value = metrics[name]
            if not self._is_finite(value):
                rejections.append(f"{name}=missing")
            elif float(value) > limit:
                rejections.append(f"{name}>{limit}")
        if not self._is_finite(metrics["goodput_requests_per_s"]):
            rejections.append("goodput_requests_per_s=missing")
        return {
            "schema_version": 1,
            "candidate": candidate.to_dict(),
            "status": status,
            "failed_requests": failed,
            "oom_count": oom,
            "error": error,
            **metrics,
            "feasible": not rejections,
            "rejection_reasons": rejections,
            "source_artifact": observation.get("source_artifact"),
            "engine_log": observation.get("engine_log"),
            "provenance": self.provenance,
        }

    def search(
        self,
        candidates: Iterable[KVAutoTuneCandidate],
        evaluator: Evaluator,
        *,
        records_jsonl: Path | None = None,
        summary_json: Path | None = None,
    ) -> KVAutoTuneResult:
        candidates = list(candidates)
        if not candidates:
            raise ValueError("KVAutoTuner requires at least one candidate")
        if records_jsonl is not None:
            records_jsonl.parent.mkdir(parents=True, exist_ok=True)
            records_jsonl.write_text("", encoding="utf-8")
        records: list[dict[str, Any]] = []
        for candidate in candidates:
            try:
                observation = evaluator(candidate)
            except Exception as exc:
                observation = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "failed_requests": 0,
                    "oom_count": 0,
                }
            record = self._record(candidate, observation)
            records.append(record)
            if records_jsonl is not None:
                with records_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        feasible = [row for row in records if row["feasible"]]
        selected = max(
            feasible,
            key=lambda row: (
                float(row["goodput_requests_per_s"]),
                float(row["total_tokens_per_s"] or 0),
                -float(row["p95_ttft_ms"]),
                -float(row["p95_itl_ms"]),
            ),
            default=None,
        )
        result = KVAutoTuneResult(
            records=tuple(records),
            selected=selected,
            constraints=self.constraints,
        )
        if summary_json is not None:
            summary_json.parent.mkdir(parents=True, exist_ok=True)
            summary_json.write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return result
