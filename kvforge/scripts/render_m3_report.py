#!/usr/bin/env python3
"""Render M3 loss, throughput, and peak-memory comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("benchmarks/processed/m3_training_summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures/m3_training_correctness.png"),
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    single = data["modes"]["single"]
    fsdp = data["modes"]["fsdp2"]
    labels = ["Single", "FSDP2 + AC"]
    colors = ["#0ea5e9", "#f97316"]
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    steps = list(range(1, len(single["losses"]) + 1))
    axes[0].plot(steps, single["losses"], marker="o", label="Single", color=colors[0])
    axes[0].plot(steps, fsdp["losses"], marker="x", linestyle="--", label="FSDP2 + AC", color=colors[1])
    axes[0].set_title("Loss numerical consistency", weight="bold")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("SFT loss")
    axes[0].legend()
    axes[0].text(
        0.03,
        0.04,
        f"max |delta| = {data['loss_consistency']['max_absolute_delta']:.2e}",
        transform=axes[0].transAxes,
        fontsize=9,
    )
    throughput = [single["mean_unique_tokens_per_s"], fsdp["mean_unique_tokens_per_s"]]
    memory = [single["peak_allocated_bytes"] / 1024**3, fsdp["peak_allocated_bytes"] / 1024**3]
    for axis, values, title, unit in (
        (axes[1], throughput, "Mean unique training throughput", "token/s"),
        (axes[2], memory, "Peak allocated VRAM per GPU", "GiB"),
    ):
        bars = axis.bar(labels, values, color=colors, width=0.58)
        axis.set_title(title, weight="bold")
        axis.set_ylabel(unit)
        axis.set_ylim(0, max(values) * 1.3)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.04,
                f"{value:.2f}",
                ha="center",
                fontsize=9,
            )
    figure.suptitle(
        "KVForge M3 — BF16 LoRA SFT, checkpoint resume, replicated correctness batch",
        fontsize=13,
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
