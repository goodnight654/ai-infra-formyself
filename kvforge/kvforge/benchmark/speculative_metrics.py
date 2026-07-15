"""Parse and delta vLLM speculative-decoding Prometheus counters."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SpecDecodeCounters:
    num_drafts: int
    num_draft_tokens: int
    num_accepted_tokens: int
    accepted_per_position: dict[int, int]


def parse_spec_decode_metrics(text: str) -> SpecDecodeCounters | None:
    num_drafts = 0
    num_draft_tokens = 0
    num_accepted_tokens = 0
    accepted_per_position: dict[int, int] = {}
    found = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.startswith("vllm:spec_decode"):
            continue
        parts = line.split(None, 1)
        metric_name = parts[0].split("{")[0]
        if not metric_name.endswith("_total") or len(parts) != 2:
            continue
        found = True
        with contextlib.suppress(ValueError):
            value = int(float(parts[1]))
            if "num_drafts" in metric_name:
                num_drafts += value
            elif "num_draft_tokens" in metric_name:
                num_draft_tokens += value
            elif "num_accepted_tokens_per_pos" in metric_name:
                marker = 'position="'
                if marker in line:
                    start = line.index(marker) + len(marker)
                    end = line.index('"', start)
                    position = int(line[start:end])
                    accepted_per_position[position] = (
                        accepted_per_position.get(position, 0) + value
                    )
            elif "num_accepted_tokens" in metric_name:
                num_accepted_tokens += value
    if not found:
        return None
    return SpecDecodeCounters(
        num_drafts=num_drafts,
        num_draft_tokens=num_draft_tokens,
        num_accepted_tokens=num_accepted_tokens,
        accepted_per_position=accepted_per_position,
    )


async def fetch_spec_decode_metrics(
    endpoint: str,
    session: Any,
) -> SpecDecodeCounters | None:
    try:
        async with session.get(f"{endpoint.rstrip('/')}/metrics") as response:
            if response.status != 200:
                return None
            return parse_spec_decode_metrics(await response.text())
    except Exception:
        # Timing benchmarks remain usable when a non-vLLM endpoint has no
        # metrics surface. G08 separately requires non-null counters.
        return None


def spec_decode_delta(
    before: SpecDecodeCounters | None,
    after: SpecDecodeCounters | None,
) -> dict[str, Any] | None:
    if before is None or after is None:
        return None
    drafts = after.num_drafts - before.num_drafts
    draft_tokens = after.num_draft_tokens - before.num_draft_tokens
    accepted = after.num_accepted_tokens - before.num_accepted_tokens
    positions = sorted(
        set(before.accepted_per_position) | set(after.accepted_per_position)
    )
    accepted_per_position = {
        position: (
            after.accepted_per_position.get(position, 0)
            - before.accepted_per_position.get(position, 0)
        )
        for position in positions
    }
    result: dict[str, Any] = {
        "before": asdict(before),
        "after": asdict(after),
        "num_drafts": drafts,
        "num_draft_tokens": draft_tokens,
        "num_accepted_tokens": accepted,
        "accepted_per_position": accepted_per_position,
        "acceptance_rate": accepted / draft_tokens if draft_tokens > 0 else None,
        "acceptance_length": 1 + accepted / drafts if drafts > 0 else None,
        "per_position_acceptance_rates": {
            position: value / drafts if drafts > 0 else None
            for position, value in accepted_per_position.items()
        },
    }
    return result
