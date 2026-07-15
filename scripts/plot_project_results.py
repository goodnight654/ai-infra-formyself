#!/usr/bin/env python3
"""Render the headline benchmark figures used by the final project summary."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"


def rows(name: str) -> list[dict[str, str]]:
    with (ROOT / "benchmarks" / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160)
    plt.close()


def training_scaling() -> None:
    data = rows("ddp_1gpu_vs_2gpu.csv")
    labels = [f"{row['world_size']} GPU" for row in data]
    values = [float(row["global_tokens_per_second"]) for row in data]
    plt.figure(figsize=(5.6, 3.5))
    plt.bar(labels, values, color=["#4c78a8", "#f58518"])
    plt.ylabel("tokens/s")
    plt.title("DDP throughput scaling")
    for index, value in enumerate(values):
        plt.text(index, value, f"{value/1000:.0f}k", ha="center", va="bottom")
    save("ddp_scaling.png")


def inference_curve() -> None:
    data = rows("vllm_concurrency_sweep.csv")
    x = [int(row["concurrency"]) for row in data]
    throughput = [float(row["output_tokens_per_s"]) for row in data]
    ttft = [float(row["mean_ttft_ms"]) for row in data]
    fig, left = plt.subplots(figsize=(6.5, 3.8))
    right = left.twinx()
    left.plot(x, throughput, "o-", color="#4c78a8", label="output tok/s")
    right.plot(x, ttft, "s--", color="#e45756", label="mean TTFT")
    left.set_xlabel("concurrency")
    left.set_ylabel("output tokens/s", color="#4c78a8")
    right.set_ylabel("mean TTFT (ms)", color="#e45756")
    left.set_title("vLLM throughput/latency trade-off")
    save("vllm_concurrency_tradeoff.png")


def optimization() -> None:
    quant = rows("quantization_comparison.csv")
    cache = rows("prefix_cache_comparison.csv")
    labels = ["BF16", "FP8", "cache on", "cache off"]
    values = [
        float(quant[0]["mean_ttft_ms"]),
        float(quant[1]["mean_ttft_ms"]),
        float(cache[0]["mean_ttft_ms"]),
        float(cache[1]["mean_ttft_ms"]),
    ]
    plt.figure(figsize=(6.2, 3.6))
    plt.bar(labels, values, color=["#4c78a8", "#72b7b2", "#54a24b", "#e45756"])
    plt.ylabel("mean TTFT (ms)")
    plt.title("Inference optimization experiments")
    for index, value in enumerate(values):
        plt.text(index, value, f"{value:.1f}", ha="center", va="bottom")
    save("inference_optimization.png")


def triton_speedup() -> None:
    data = rows("triton_rmsnorm_vs_torch.csv")
    triton = [row for row in data if row.get("implementation") == "triton"]
    labels = [f"{row['rows']}x{row['hidden_size']}\n{row['dtype']}" for row in triton]
    values = [float(row["speedup_vs_torch"]) for row in triton]
    order = sorted(range(len(values)), key=values.__getitem__)[-10:]
    plt.figure(figsize=(8.2, 4.2))
    plt.bar([labels[index] for index in order], [values[index] for index in order], color="#b279a2")
    plt.ylabel("speedup vs explicit PyTorch")
    plt.title("Top 10 Triton RMSNorm configurations")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    save("triton_rmsnorm_speedup.png")


def k8s_scheduler_tradeoff() -> None:
    data = rows("k8s_scheduler_strategies.csv")
    labels = [row["strategy"] for row in data]
    max_cpu = [float(row["max_node_cpu_utilization"]) * 100 for row in data]
    placement_nodes = [float(row["placement_nodes"]) for row in data]
    fig, left = plt.subplots(figsize=(6.4, 3.8))
    right = left.twinx()
    positions = list(range(len(labels)))
    left.bar(positions, max_cpu, width=0.55, color="#4c78a8", label="max node CPU")
    right.plot(positions, placement_nodes, "o--", color="#e45756", label="placement nodes")
    left.set_xticks(positions, labels)
    left.set_ylabel("max node CPU utilization (%)", color="#4c78a8")
    right.set_ylabel("nodes receiving workloads", color="#e45756")
    right.set_ylim(0, max(placement_nodes) + 1)
    left.set_title("Kubernetes scheduling strategy trade-off")
    save("k8s_scheduler_tradeoff.png")


def main() -> None:
    training_scaling()
    inference_curve()
    optimization()
    triton_speedup()
    k8s_scheduler_tradeoff()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
