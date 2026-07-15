#!/usr/bin/env python3
"""Compare KVForge GRPO loss and gradients with installed TRL internals."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.rl.grpo import grpo_loss
from kvforge.rl.trl_reference import trl_grpo_loss


def main() -> int:
    root = ROOT
    cases = [
        {"seed": 17, "batch": 4, "tokens": 5, "beta": 0.0},
        {"seed": 23, "batch": 8, "tokens": 7, "beta": 0.04},
        {"seed": 31, "batch": 3, "tokens": 11, "beta": 0.1},
    ]
    records: list[dict[str, object]] = []
    reference_provenance: dict[str, object] | None = None
    for case in cases:
        torch.manual_seed(int(case["seed"]))
        shape = (int(case["batch"]), int(case["tokens"]))
        current = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        old = current.detach() + torch.randn(shape, dtype=torch.float64) * 0.25
        advantages = torch.randn(shape[0], dtype=torch.float64)
        lengths = torch.randint(1, shape[1] + 1, (shape[0],))
        positions = torch.arange(shape[1]).unsqueeze(0)
        mask = (positions < lengths.unsqueeze(1)).to(torch.float64)
        reference = current.detach() + torch.randn(shape, dtype=torch.float64) * 0.15
        beta = float(case["beta"])
        ours, _ = grpo_loss(
            current,
            old,
            advantages,
            mask,
            clip_epsilon=0.2,
            reference_log_probs=reference if beta else None,
            beta=beta,
        )
        ours_gradient = torch.autograd.grad(ours, current, retain_graph=True)[0]
        reference_loss, provenance = trl_grpo_loss(
            current,
            old,
            advantages,
            mask,
            clip_epsilon=0.2,
            reference_log_probs=reference if beta else None,
            beta=beta,
        )
        reference_gradient = torch.autograd.grad(reference_loss, current)[0]
        reference_provenance = provenance
        records.append(
            {
                **case,
                "active_tokens": int(mask.sum().item()),
                "kvforge_loss": float(ours.detach().item()),
                "trl_loss": float(reference_loss.detach().item()),
                "absolute_loss_error": float((ours - reference_loss).abs().item()),
                "max_absolute_gradient_error": float(
                    (ours_gradient - reference_gradient).abs().max().item()
                ),
            }
        )
    tolerance = 1e-12
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "experiment": "G21 KVForge GRPO vs installed TRL GRPOTrainer._compute_loss",
        "reference": reference_provenance,
        "dtype": "float64",
        "clip_epsilon": 0.2,
        "tolerance": tolerance,
        "cases": records,
        "max_absolute_loss_error": max(
            float(item["absolute_loss_error"]) for item in records
        ),
        "max_absolute_gradient_error": max(
            float(item["max_absolute_gradient_error"]) for item in records
        ),
    }
    result["pass"] = (
        result["max_absolute_loss_error"] <= tolerance
        and result["max_absolute_gradient_error"] <= tolerance
    )
    output = root / "artifacts/g21_trl_grpo_reference.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["pass"]:
        raise RuntimeError("KVForge and TRL GRPO loss mismatch")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
