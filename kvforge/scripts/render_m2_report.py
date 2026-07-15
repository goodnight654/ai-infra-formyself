#!/usr/bin/env python3
"""Render the M2 routing/cache comparison figure from the processed artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "round_robin": "Round-Robin",
    "least_queue": "Least-Queue",
    "prefix_affinity": "Prefix-Affinity",
}
COLORS = ["#64748b", "#0ea5e9", "#f97316"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("benchmarks/processed/m2_kv_control_summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures/m2_prefix_routing_comparison.png"),
    )
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    results = payload["results"]
    labels = [LABELS[result["router_policy"]] for result in results]
    cache_rates = [result["backend_metric_delta"]["prefix_hit_rate"] * 100 for result in results]
    ttfts = [result["benchmark"]["p95_ttft_ms"] for result in results]
    throughput = [result["benchmark"]["output_tokens_per_s"] for result in results]
    splits = [result["routing"]["route_keys_split_across_replicas"] for result in results]

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [
        (cache_rates, "Prefix-cache hit rate (%)", (0, 100), "%.2f%%"),
        (ttfts, "p95 TTFT (ms, lower is better)", (0, max(ttfts) * 1.25), "%.2f"),
        (throughput, "Output throughput (token/s)", (0, max(throughput) * 1.25), "%.1f"),
    ]
    for axis, (values, title, limits, value_format) in zip(axes, panels):
        bars = axis.bar(labels, values, color=COLORS, width=0.62)
        axis.set_title(title, fontsize=11, weight="bold")
        axis.set_ylim(*limits)
        axis.tick_params(axis="x", rotation=18)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + limits[1] * 0.025,
                value_format % value,
                ha="center",
                va="bottom",
                fontsize=9,
            )
    axes[0].text(
        0.02,
        0.04,
        "Prefix groups split across replicas: " + ", ".join(map(str, splits)),
        transform=axes[0].transAxes,
        fontsize=8,
        color="#334155",
    )
    figure.suptitle(
        "KVForge M2 — 2,048-token prompts, 1,792-token shared prefix, 3 groups, c=8",
        fontsize=13,
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
