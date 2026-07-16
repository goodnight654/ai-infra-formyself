"""Local checkpoint inventory and conservative model-scale capacity boundaries."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from kvforge.models.registry import inspect_model


NOMINAL_PARAMETER_TIERS = (
    ("small_7b", "7B-14B", 7_000_000_000),
    ("small_14b", "7B-14B", 14_000_000_000),
    ("medium_20b", "20B-40B", 20_000_000_000),
    ("medium_40b", "20B-40B", 40_000_000_000),
    ("large_60b", "60B-70B", 60_000_000_000),
    ("large_70b", "60B-70B", 70_000_000_000),
)

WEIGHT_FORMATS = {
    "bf16": {"bits_per_parameter_floor": 16, "runtime_overhead_included": False},
    "fp8_or_int8": {"bits_per_parameter_floor": 8, "runtime_overhead_included": False},
    "int4": {"bits_per_parameter_floor": 4, "runtime_overhead_included": False},
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def minimum_weight_bytes(parameter_count: int, bits_per_parameter: int) -> int:
    """Return a mathematical payload floor, excluding every runtime overhead."""

    if parameter_count <= 0:
        raise ValueError("parameter_count must be positive")
    if bits_per_parameter <= 0:
        raise ValueError("bits_per_parameter must be positive")
    return math.ceil(parameter_count * bits_per_parameter / 8)


def capacity_floor_assessment(
    *,
    parameter_count: int,
    bits_per_parameter: int,
    per_gpu_total_bytes: int,
    gpu_count: int = 2,
    operational_fraction: float = 0.90,
) -> dict[str, Any]:
    """Prove only impossible cases; a fitting floor never proves runtime fit."""

    if per_gpu_total_bytes <= 0 or gpu_count <= 0:
        raise ValueError("GPU capacity and count must be positive")
    if not 0 < operational_fraction <= 1:
        raise ValueError("operational_fraction must be in (0, 1]")
    total = minimum_weight_bytes(parameter_count, bits_per_parameter)
    per_gpu_tp = math.ceil(total / gpu_count)
    operational = int(per_gpu_total_bytes * operational_fraction)
    single_physical_impossible = total > per_gpu_total_bytes
    single_operational_floor_exceeds_budget = total > operational
    tp_physical_impossible = per_gpu_tp > per_gpu_total_bytes
    tp_operational_floor_exceeds_budget = per_gpu_tp > operational
    return {
        "parameter_count": parameter_count,
        "bits_per_parameter_floor": bits_per_parameter,
        "weight_payload_floor_bytes": total,
        "per_gpu_total_bytes": per_gpu_total_bytes,
        "operational_fraction": operational_fraction,
        "operational_budget_bytes": operational,
        "single": {
            "weight_floor_bytes_per_gpu": total,
            "physical_impossible_by_weight_floor": single_physical_impossible,
            "floor_exceeds_operational_budget": single_operational_floor_exceeds_budget,
            "verdict": (
                "proven_not_fit_by_weight_floor"
                if single_physical_impossible
                else "not_disqualified_by_floor_runtime_measurement_required"
            ),
        },
        f"tp{gpu_count}": {
            "weight_floor_bytes_per_gpu": per_gpu_tp,
            "physical_impossible_by_weight_floor": tp_physical_impossible,
            "floor_exceeds_operational_budget": tp_operational_floor_exceeds_budget,
            "verdict": (
                "proven_not_fit_by_weight_floor"
                if tp_physical_impossible
                else "not_disqualified_by_floor_runtime_measurement_required"
            ),
        },
        "excluded_from_floor": [
            "allocator fragmentation",
            "quantization scales and metadata",
            "temporary load buffers",
            "CUDA and NCCL workspaces",
            "KV cache",
            "activations",
            "sampler and logits buffers",
        ],
        "interpretation": (
            "A floor above physical memory proves non-fit. A floor below memory "
            "does not prove fit because all runtime overheads are excluded."
        ),
    }


def build_nominal_scale_matrix(
    *,
    per_gpu_total_bytes: int,
    gpu_count: int,
    discovered_repo_ids: Iterable[str],
    cache_roots: Iterable[Path],
) -> list[dict[str, Any]]:
    repo_ids = sorted(set(str(value) for value in discovered_repo_ids))
    roots = [str(Path(root).expanduser().resolve()) for root in cache_roots]
    rows = []
    for tier_id, range_label, parameter_count in NOMINAL_PARAMETER_TIERS:
        formats = {
            name: capacity_floor_assessment(
                parameter_count=parameter_count,
                bits_per_parameter=int(metadata["bits_per_parameter_floor"]),
                per_gpu_total_bytes=per_gpu_total_bytes,
                gpu_count=gpu_count,
            )
            for name, metadata in WEIGHT_FORMATS.items()
        }
        bf16 = formats["bf16"]
        rows.append(
            {
                "tier_id": tier_id,
                "range": range_label,
                "nominal_parameter_count": parameter_count,
                "model_specific_checkpoint": None,
                "runtime_status": "blocked_missing_checkpoint",
                "blocker": {
                    "type": "missing_local_checkpoint",
                    "message": (
                        "No complete local checkpoint in this nominal tier was found; "
                        "network download is not part of the formal run and no model-specific "
                        "architecture/KV/load claim is made."
                    ),
                    "searched_cache_roots": roots,
                    "discovered_repo_ids": repo_ids,
                },
                "capacity_floors": formats,
                "bf16_single_boundary": bf16["single"]["verdict"],
                "conditional_strategy": (
                    "BF16 requires TP2 or weight quantization before runtime validation"
                    if bf16["single"]["physical_impossible_by_weight_floor"]
                    else "single/DP2 remains capacity-eligible by floor, but a real checkpoint load is required"
                ),
                "kv_capacity_status": "unknown_without_model_architecture",
                "performance_status": "not_run",
            }
        )
    return rows


def _repo_id(model_directory: Path) -> str:
    name = model_directory.name
    if not name.startswith("models--"):
        return name
    return name.removeprefix("models--").replace("--", "/")


def discover_local_hf_snapshots(cache_roots: Iterable[Path]) -> dict[str, Any]:
    """Inventory complete and incomplete snapshots without network access."""

    roots = [Path(root).expanduser().resolve() for root in cache_roots]
    records: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            records.append(
                {
                    "cache_root": str(root),
                    "status": "missing_cache_root",
                }
            )
            continue
        for model_directory in sorted(root.glob("models--*")):
            snapshots = model_directory / "snapshots"
            if not snapshots.is_dir():
                records.append(
                    {
                        "cache_root": str(root),
                        "repo_id": _repo_id(model_directory),
                        "status": "missing_snapshots_directory",
                    }
                )
                continue
            for snapshot in sorted(path for path in snapshots.iterdir() if path.is_dir()):
                config_path = snapshot / "config.json"
                weight_files = sorted(
                    {
                        *snapshot.glob("*.safetensors"),
                        *snapshot.glob("*.bin"),
                        *snapshot.glob("*.pt"),
                        *snapshot.glob("*.pth"),
                    }
                )
                base = {
                    "cache_root": str(root),
                    "repo_id": _repo_id(model_directory),
                    "snapshot": snapshot.name,
                    "snapshot_path": str(snapshot.resolve()),
                    "config_present": config_path.is_file(),
                    "weight_files": [
                        {
                            "name": path.name,
                            "bytes": path.stat().st_size,
                            "sha256": _sha256(path),
                        }
                        for path in weight_files
                        if path.is_file()
                    ],
                }
                base["weight_bytes_on_disk"] = sum(
                    int(item["bytes"]) for item in base["weight_files"]
                )
                if not config_path.is_file() or not base["weight_files"]:
                    records.append({**base, "status": "incomplete_snapshot"})
                    continue
                try:
                    manifest = inspect_model(snapshot, kv_dtype="bf16")
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    records.append(
                        {
                            **base,
                            "status": "complete_local_checkpoint",
                            "model_type": manifest["model_type"],
                            "architectures": manifest["architectures"],
                            "parameter_count": manifest["stored_tensors"]["parameter_count"],
                            "tensor_count": manifest["stored_tensors"]["tensor_count"],
                            "stored_dtypes": manifest["stored_tensors"]["dtype_elements"],
                            "declared_dtype": manifest["dtype_declared"],
                            "checkpoint_quantization_method": manifest[
                                "checkpoint_quantization_method"
                            ],
                            "structure": manifest["structure"],
                            "kv_bf16_bytes_per_token": manifest["kv_estimate"][
                                "bytes_per_token"
                            ],
                            "is_causal_lm": any(
                                str(name).endswith("ForCausalLM")
                                for name in config.get("architectures", [])
                            ),
                        }
                    )
                except Exception as exc:
                    records.append(
                        {
                            **base,
                            "status": "inspection_failed",
                            "inspection_error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    complete = [
        record for record in records if record.get("status") == "complete_local_checkpoint"
    ]
    return {
        "cache_roots": [str(root) for root in roots],
        "network_access_used": False,
        "records": records,
        "complete_checkpoint_count": len(complete),
        "complete_causal_lm_count": sum(bool(record.get("is_causal_lm")) for record in complete),
        "discovered_repo_ids": sorted(
            {str(record["repo_id"]) for record in records if record.get("repo_id")}
        ),
    }
