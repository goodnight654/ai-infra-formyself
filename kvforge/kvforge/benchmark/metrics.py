"""Request-level serving metrics and SLO-aware aggregation."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Iterable


def percentile(values: Iterable[float], quantile: float) -> float:
    values = sorted(float(value) for value in values)
    if not values:
        return math.nan
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    position = (len(values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - position) + values[upper] * (position - lower)


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    endpoint: str
    started_offset_s: float
    e2e_s: float
    ttft_s: float | None
    token_arrival_offsets_s: tuple[float, ...]
    prompt_tokens: int
    completion_tokens: int
    status: str
    error: str = ""
    cached_prompt_tokens: int = 0
    replica_id: str = ""
    policy_version: str = ""
    route_key: str = ""
    prefix_owner_hit: bool = False
    output_text: str = ""

    @property
    def itl_values_s(self) -> tuple[float, ...]:
        return tuple(
            current - previous
            for previous, current in zip(
                self.token_arrival_offsets_s,
                self.token_arrival_offsets_s[1:],
            )
        )

    @property
    def mean_itl_s(self) -> float | None:
        values = self.itl_values_s
        return statistics.fmean(values) if values else None

    @property
    def tpot_s(self) -> float | None:
        if self.completion_tokens < 2 or self.ttft_s is None:
            return None
        return (self.e2e_s - self.ttft_s) / (self.completion_tokens - 1)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["mean_itl_s"] = self.mean_itl_s
        payload["tpot_s"] = self.tpot_s
        return payload


def summarize_requests(
    records: list[RequestRecord],
    *,
    wall_time_s: float,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    slo_e2e_ms: float,
) -> dict[str, object]:
    successful = [record for record in records if record.status == "ok"]
    ttfts = [record.ttft_s * 1000 for record in successful if record.ttft_s is not None]
    e2e = [record.e2e_s * 1000 for record in successful]
    per_request_itl = [
        record.mean_itl_s * 1000
        for record in successful
        if record.mean_itl_s is not None
    ]
    tpots = [record.tpot_s * 1000 for record in successful if record.tpot_s is not None]
    total_prompt = sum(record.prompt_tokens for record in successful)
    total_completion = sum(record.completion_tokens for record in successful)
    total_cached_prompt = sum(record.cached_prompt_tokens for record in successful)
    prefix_owner_hits = sum(bool(record.prefix_owner_hit) for record in successful)
    replica_counts: dict[str, int] = {}
    for record in successful:
        if record.replica_id:
            replica_counts[record.replica_id] = replica_counts.get(record.replica_id, 0) + 1
    good = [
        record
        for record in successful
        if record.ttft_s is not None
        and record.ttft_s * 1000 <= slo_ttft_ms
        and record.e2e_s * 1000 <= slo_e2e_ms
        and (record.mean_itl_s is None or record.mean_itl_s * 1000 <= slo_itl_ms)
    ]

    def stats(name: str, values: list[float]) -> dict[str, float]:
        return {
            f"mean_{name}": statistics.fmean(values) if values else math.nan,
            f"p50_{name}": percentile(values, 0.50),
            f"p95_{name}": percentile(values, 0.95),
            f"p99_{name}": percentile(values, 0.99),
        }

    return {
        "request_count": len(records),
        "successful_requests": len(successful),
        "failed_requests": len(records) - len(successful),
        "wall_time_s": wall_time_s,
        "requests_per_s": len(successful) / wall_time_s if wall_time_s else math.nan,
        "input_tokens_per_s": total_prompt / wall_time_s if wall_time_s else math.nan,
        "output_tokens_per_s": total_completion / wall_time_s if wall_time_s else math.nan,
        "total_tokens_per_s": (total_prompt + total_completion) / wall_time_s if wall_time_s else math.nan,
        "cached_prompt_tokens": total_cached_prompt,
        "prompt_cache_hit_rate": total_cached_prompt / total_prompt if total_prompt else 0.0,
        "prefix_owner_hits": prefix_owner_hits,
        "prefix_owner_hit_rate": prefix_owner_hits / len(successful) if successful else 0.0,
        "replica_request_counts": replica_counts,
        "good_requests": len(good),
        "goodput_requests_per_s": len(good) / wall_time_s if wall_time_s else math.nan,
        "slo": {
            "ttft_ms": slo_ttft_ms,
            "itl_ms": slo_itl_ms,
            "e2e_ms": slo_e2e_ms,
        },
        **stats("ttft_ms", ttfts),
        **stats("itl_ms", per_request_itl),
        **stats("tpot_ms", tpots),
        **stats("e2e_ms", e2e),
        "errors": sorted({record.error for record in records if record.error}),
    }
