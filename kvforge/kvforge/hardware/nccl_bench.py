"""Small, auditable PyTorch/NCCL collective benchmark for M0.

Launch with ``python -m torch.distributed.run --standalone --nproc-per-node=2
-m kvforge.hardware.nccl_bench``. The benchmark records the slowest rank, which
is the latency that limits the collective as a whole.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence


def bus_bandwidth_factor(collective: str, world_size: int) -> float:
    """Return the nccl-tests-style algorithmic-to-bus bandwidth factor."""

    if world_size < 1:
        raise ValueError("world_size must be positive")
    if collective == "all_reduce":
        return 2.0 * (world_size - 1) / world_size
    if collective == "all_gather":
        return (world_size - 1) / world_size
    if collective == "broadcast":
        return 1.0
    raise ValueError(f"unsupported collective: {collective}")


def algorithmic_payload_bytes(
    collective: str,
    per_rank_input_bytes: int,
    world_size: int,
) -> int:
    """Return the logical nccl-tests message size used for ``algbw``.

    All-gather's reported message is the concatenated output across ranks, not
    one rank's input shard. Keeping that distinction makes the derived bus
    bandwidth directly comparable with nccl-tests.
    """

    if per_rank_input_bytes <= 0 or world_size < 1:
        raise ValueError("payload bytes and world_size must be positive")
    if collective == "all_gather":
        return per_rank_input_bytes * world_size
    if collective in {"all_reduce", "broadcast"}:
        return per_rank_input_bytes
    raise ValueError(f"unsupported collective: {collective}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/nccl_bandwidth.json"))
    parser.add_argument(
        "--collectives",
        nargs="+",
        choices=("all_reduce", "all_gather", "broadcast"),
        default=("all_reduce", "all_gather", "broadcast"),
    )
    parser.add_argument(
        "--numel",
        nargs="+",
        type=int,
        default=(262_144, 1_048_576, 4_194_304, 16_777_216),
    )
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--timeout-sec", type=int, default=120)
    return parser


def _run() -> int:
    args = _build_parser().parse_args()
    if args.warmup < 0 or args.repeat <= 0:
        raise ValueError("warmup must be >= 0 and repeat must be > 0")
    if any(numel <= 0 for numel in args.numel):
        raise ValueError("all numel values must be positive")

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=args.timeout_sec))
    device = torch.device("cuda", local_rank)
    dtype = getattr(torch, args.dtype)
    torch.cuda.reset_peak_memory_stats(device)

    device_info = {
        "rank": rank,
        "local_rank": local_rank,
        "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
    }
    devices: list[dict[str, object] | None] = [None] * world_size

    results: list[dict[str, object]] = []
    for collective in args.collectives:
        for numel in args.numel:
            source = torch.ones(numel, device=device, dtype=dtype)
            gathered = (
                torch.empty(numel * world_size, device=device, dtype=dtype)
                if collective == "all_gather"
                else None
            )

            def op() -> None:
                if collective == "all_reduce":
                    dist.all_reduce(source)
                elif collective == "all_gather":
                    assert gathered is not None
                    dist.all_gather_into_tensor(gathered, source)
                elif collective == "broadcast":
                    dist.broadcast(source, src=0)
                else:  # pragma: no cover - parser prevents this branch
                    raise AssertionError(collective)

            for _ in range(args.warmup):
                op()
            torch.cuda.synchronize(device)
            dist.barrier()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.repeat):
                op()
            end.record()
            end.synchronize()
            local_avg_ms = start.elapsed_time(end) / args.repeat

            duration = torch.tensor(local_avg_ms, device=device, dtype=torch.float64)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            avg_ms = float(duration.item())
            payload_bytes = source.numel() * source.element_size()
            logical_bytes = algorithmic_payload_bytes(
                collective,
                payload_bytes,
                world_size,
            )
            algorithmic_gbps = logical_bytes / (avg_ms / 1000.0) / 1e9
            results.append(
                {
                    "collective": collective,
                    "numel_per_rank": numel,
                    "payload_bytes_per_rank": payload_bytes,
                    "algorithmic_payload_bytes": logical_bytes,
                    "dtype": args.dtype,
                    "world_size": world_size,
                    "avg_ms_slowest_rank": avg_ms,
                    "algorithmic_bandwidth_gbps": algorithmic_gbps,
                    "bus_bandwidth_gbps": algorithmic_gbps
                    * bus_bandwidth_factor(collective, world_size),
                    "warmup": args.warmup,
                    "repeat": args.repeat,
                    "status": "ok",
                }
            )
            del source, gathered

    # Gather descriptive metadata only after the requested benchmark. This
    # ensures a one-element diagnostic actually fails (or succeeds) first on
    # the named collective instead of on this auxiliary object collective.
    dist.all_gather_object(devices, device_info)
    peak_memory = torch.cuda.max_memory_allocated(device)
    peaks: list[int | None] = [None] * world_size
    dist.all_gather_object(peaks, peak_memory)
    dist.barrier()

    if rank == 0:
        payload = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
            "backend": "nccl",
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "nccl_version": ".".join(str(value) for value in torch.cuda.nccl.version()),
            "environment": {
                key: os.environ.get(key)
                for key in ("CUDA_VISIBLE_DEVICES", "NCCL_P2P_DISABLE", "NCCL_DEBUG")
            },
            "devices": devices,
            "peak_memory_bytes_by_rank": peaks,
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
