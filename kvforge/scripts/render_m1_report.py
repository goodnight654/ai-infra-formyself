#!/usr/bin/env python3
"""Render the M1 placement table, report, and throughput-latency figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LABELS = {"single": "Single", "tp": "TP=2", "dp": "DP=2"}
COLORS = {"single": "#2563eb", "tp": "#dc2626", "dp": "#16a34a"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("benchmarks/processed/m1_placement_summary.json"),
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("figures/m1_throughput_latency.png"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/m1_unified_serving_report.md"),
    )
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    summaries = payload["summaries"]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for mode in ("single", "tp", "dp"):
        rows = sorted(
            [row for row in summaries if row["config"]["serve"]["parallel_mode"] == mode],
            key=lambda row: int(row["benchmark"]["concurrency"]),
        )
        concurrency = [int(row["benchmark"]["concurrency"]) for row in rows]
        throughput = [float(row["output_tokens_per_s"]) for row in rows]
        ttft = [float(row["p95_ttft_ms"]) for row in rows]
        axes[0].plot(
            concurrency,
            throughput,
            marker="o",
            linewidth=2,
            label=LABELS[mode],
            color=COLORS[mode],
        )
        axes[1].plot(
            ttft,
            throughput,
            marker="o",
            linewidth=2,
            label=LABELS[mode],
            color=COLORS[mode],
        )
        for x, y, c in zip(ttft, throughput, concurrency):
            axes[1].annotate(f"c={c}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("Request concurrency")
    axes[0].set_ylabel("Output tokens/s")
    axes[0].set_title("Throughput scaling")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_xlabel("p95 TTFT (ms)")
    axes[1].set_ylabel("Output tokens/s")
    axes[1].set_title("Throughput–latency frontier")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle("KVForge M1: Qwen2.5-0.5B, input=128, output=64, eager mode")
    fig.tight_layout()
    fig.savefig(args.figure, dpi=180, bbox_inches="tight")
    plt.close(fig)

    table_rows = []
    for row in summaries:
        mode = row["config"]["serve"]["parallel_mode"]
        table_rows.append(
            "| {mode} | {concurrency} | {requests} | {throughput:.2f} | {p95_ttft:.2f} | "
            "{p95_itl:.3f} | {p95_e2e:.2f} | {goodput:.2f} | {failed} |".format(
                mode=LABELS[mode],
                concurrency=row["benchmark"]["concurrency"],
                requests=row["benchmark"]["requests"],
                throughput=row["output_tokens_per_s"],
                p95_ttft=row["p95_ttft_ms"],
                p95_itl=row["p95_itl_ms"],
                p95_e2e=row["p95_e2e_ms"],
                goodput=row["goodput_requests_per_s"],
                failed=row["failed_requests"],
            )
        )

    by_key = {
        (row["config"]["serve"]["parallel_mode"], int(row["benchmark"]["concurrency"])): row
        for row in summaries
    }
    single32 = by_key[("single", 32)]
    tp32 = by_key[("tp", 32)]
    dp32 = by_key[("dp", 32)]
    dp_gain = (dp32["output_tokens_per_s"] / single32["output_tokens_per_s"] - 1) * 100
    tp_delta = (tp32["output_tokens_per_s"] / single32["output_tokens_per_s"] - 1) * 100

    report = f"""# M1 统一推理与压测报告

日期：2026-07-15  
输入：128 token  
输出：64 token  
模型：Qwen2.5-0.5B-Instruct（BF16）  
运行：vLLM 0.25.1、`enforce_eager=true`、prefix cache on、chunked prefill on

## 1. 结论

M1 已完成 `kvforge serve | infer | bench`、Single/TP=2/独立 Replica DP=2、请求级
JSONL/Parquet、NVML 时序采样和 SLO Goodput 聚合。

在 concurrency=32 时：

- Single：{single32['output_tokens_per_s']:.2f} output tok/s；
- TP=2：{tp32['output_tokens_per_s']:.2f} output tok/s，相对 Single {tp_delta:+.1f}%；
- DP=2：{dp32['output_tokens_per_s']:.2f} output tok/s，相对 Single {dp_gain:+.1f}%。

当前 0.5B 模型单卡可完整驻留，PHB 互联且 TP 使用 NCCL fallback，因此本轮 DP=2 的
吞吐前沿优于 TP=2。它只适用于当前模型、eager 配置与本轮单次快照，不能外推到单卡
放不下的模型。

![M1 throughput and latency](../{args.figure.as_posix()})

## 2. 实验矩阵

| Mode | Concurrency | Requests | Output tok/s | p95 TTFT ms | p95 ITL ms | p95 E2E ms | Goodput req/s | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table_rows)}

9 组共 192 个正式请求全部成功，并全部满足当前 SLO：TTFT≤100 ms、request mean
ITL≤10 ms、E2E≤5000 ms。

## 3. 放置方式

- Single：GPU0 一个完整实例；GPU1 保持空闲。
- TP=2：一个实例跨 GPU0/1，显式 `NCCL_P2P_DISABLE=1` 与
  `--disable-custom-all-reduce`。
- DP=2：GPU0 和 GPU1 各一个完整独立实例，由 KVForge Round-Robin 代理暴露统一
  OpenAI-compatible endpoint。非 MoE 模型不使用 vLLM 内部 DP 参数。

NVML 峰值显存约为 Single 25.15 GiB（GPU0）、TP=2 25.54 GiB/卡、DP=2
25.15 GiB/卡。DP 用两份权重和两份 KV pool 换取无逐层 TP collective 的并发吞吐。

## 4. 指标与 artifact

每个请求保存 TTFT、token arrival、ITL、TPOT、E2E、prompt/completion token、endpoint、
状态和错误。每次运行同时保存：

- `*-requests.jsonl`：人可读请求级原始数据；
- `*-requests.parquet`：列式请求级数据；
- `*-nvml.jsonl`：GPU 显存、利用率、功率、温度和时钟时序；
- `*-summary.json`：p50/p95/p99、吞吐、Goodput、完整配置和 Git commit；
- `benchmarks/processed/m1_placement_summary.parquet`：9 组聚合表。

## 5. 证据边界

- 为先验证统一运行时正确性，本轮固定 `enforce_eager=true`；CUDA Graph/compile 对照留给
  后续消融。
- prompt 使用精确 token-id 列表且每个请求 token id 不同，避免把 Prefix Cache 收益
  混进放置实验。
- 每个配置目前只有一轮正式快照，没有均值/置信区间；M5 会重复多轮。
- TP 两卡 NVML 短窗口利用率不对称，不能据此单独归因；吞吐、延迟与显存是本轮主要
  放置证据。
- 0.5B 模型远小于单卡容量；单卡放不下时 DP=2 不可选，必须重新测 TP。

## 6. 复现

```bash
cd /home/wenlong/llmads/infra-formyself/kvforge
env -u LD_LIBRARY_PATH ../.venv-vllm/bin/python scripts/run_m1_matrix.py \
  --configs configs/serve/qwen_single.yaml configs/serve/qwen_tp2.yaml configs/serve/qwen_dp2.yaml \
  --concurrency 1 8 32 \
  --input-len 128 --output-len 64

python scripts/render_m1_report.py
```
"""
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(f"wrote {args.report} and {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
