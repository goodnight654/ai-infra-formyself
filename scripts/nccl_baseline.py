#!/usr/bin/env python3
import argparse
import csv
import os
import socket
import time
from datetime import datetime
from datetime import timedelta
from pathlib import Path


def estimate_all_reduce_bus_bandwidth_gbps(numel, element_size, world_size, avg_ms):
    if avg_ms <= 0 or world_size <= 1:
        return 0.0
    bytes_per_tensor = numel * element_size
    transferred_bytes = bytes_per_tensor * 2 * (world_size - 1)
    return transferred_bytes / (avg_ms / 1000.0) / 1e9


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "timestamp",
        "hostname",
        "backend",
        "world_size",
        "local_rank",
        "dtype",
        "numel",
        "bytes",
        "warmup",
        "repeat",
        "avg_ms",
        "bus_bandwidth_gbps",
        "nccl_p2p_disable",
        "status",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def skipped_row(args, error):
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "backend": "nccl",
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        "dtype": args.dtype,
        "numel": 0,
        "bytes": 0,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "avg_ms": 0.0,
        "bus_bandwidth_gbps": 0.0,
        "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE", ""),
        "status": "skipped",
        "error": error,
    }


def run_benchmark(args):
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        return [skipped_row(args, "torch.cuda.is_available() is false")]

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 2:
        return [skipped_row(args, "launch with torchrun --nproc_per_node >= 2")]

    torch.cuda.set_device(local_rank)
    if args.verbose:
        print(f"rank={os.environ.get('RANK')} local_rank={local_rank} before init_process_group", flush=True)
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=args.dist_timeout_sec))
    if args.verbose:
        print(f"rank={dist.get_rank()} after init_process_group", flush=True)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    element_size = torch.empty((), dtype=dtype, device="cuda").element_size()

    rows = []
    try:
        for numel in args.numel:
            if args.verbose and dist.get_rank() == 0:
                print(f"running all_reduce numel={numel}", flush=True)
            tensor = torch.ones(numel, dtype=dtype, device="cuda")
            for _ in range(args.warmup):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(args.repeat):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            avg_ms = elapsed * 1000.0 / args.repeat
            if dist.get_rank() == 0:
                rows.append(
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "hostname": socket.gethostname(),
                        "backend": "nccl",
                        "world_size": world_size,
                        "local_rank": local_rank,
                        "dtype": args.dtype,
                        "numel": numel,
                        "bytes": numel * element_size,
                        "warmup": args.warmup,
                        "repeat": args.repeat,
                        "avg_ms": f"{avg_ms:.6f}",
                        "bus_bandwidth_gbps": f"{estimate_all_reduce_bus_bandwidth_gbps(numel, element_size, world_size, avg_ms):.6f}",
                        "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE", ""),
                        "status": "ok",
                        "error": "",
                    }
                )
    finally:
        dist.destroy_process_group()
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Measure NCCL all-reduce baseline with torchrun.")
    parser.add_argument("--output", default="benchmarks/nccl_baseline.csv")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--numel", type=int, nargs="+", default=[262144, 1048576, 4194304, 16777216])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--dist-timeout-sec", type=int, default=60)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        rows = run_benchmark(args)
    except Exception as exc:
        rows = [skipped_row(args, repr(exc))]
    if int(os.environ.get("RANK", "0")) == 0:
        write_rows(args.output, rows)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
