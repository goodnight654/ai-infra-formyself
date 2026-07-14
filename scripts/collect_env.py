#!/usr/bin/env python3
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from shutil import which


def run_command(args, timeout=20):
    try:
        completed = subprocess.run(
            args,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return {"status": "missing", "returncode": None, "stdout": "", "stderr": f"{args[0]} not found"}
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "timeout",
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
        }

    return {
        "status": "ok" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def parse_nvidia_smi_gpu_csv(raw):
    rows = []
    reader = csv.reader(raw.splitlines())
    for row in reader:
        if len(row) < 4:
            continue
        rows.append(
            {
                "index": row[0].strip(),
                "name": row[1].strip(),
                "memory_total_mib": row[2].strip(),
                "driver_version": row[3].strip(),
            }
        )
    return rows


def parse_cuda_version_from_nvidia_smi(raw):
    match = re.search(r"CUDA Version:\s*([0-9.]+)", raw)
    return match.group(1) if match else "unknown"


def parse_nvcc_release(raw):
    match = re.search(r"release\s+([0-9.]+)", raw)
    return match.group(1) if match else "unavailable"


def read_os_release():
    path = Path("/etc/os-release")
    if not path.exists():
        return platform.platform()
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"')
    return values.get("PRETTY_NAME") or values.get("NAME") or platform.platform()


def collect_torch_info():
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": repr(exc)}

    info = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "nccl_version": None,
        "devices": [],
    }
    if hasattr(torch.cuda, "nccl"):
        try:
            info["nccl_version"] = ".".join(str(part) for part in torch.cuda.nccl.version())
        except Exception as exc:
            info["nccl_version"] = f"unavailable: {exc!r}"

    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["devices"].append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "total_memory_bytes": props.total_memory,
                    "total_memory_gib": round(props.total_memory / 1024**3, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return info


def get_package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def command_path(name):
    return which(name) or "not found"


def collect_environment():
    nvidia_query = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    nvidia_full = run_command(["nvidia-smi"])
    nvcc = run_command(["nvcc", "--version"])

    return {
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "system": {
            "os": read_os_release(),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
        },
        "commands": {
            "nvidia_smi_query": nvidia_query,
            "nvidia_smi": nvidia_full,
            "nvcc": nvcc,
        },
        "command_paths": {
            "nvidia-smi": command_path("nvidia-smi"),
            "nvcc": command_path("nvcc"),
            "nccl": command_path("nccl"),
        },
        "gpu_inventory": parse_nvidia_smi_gpu_csv(nvidia_query["stdout"]) if nvidia_query["status"] == "ok" else [],
        "driver_cuda_version": parse_cuda_version_from_nvidia_smi(nvidia_full["stdout"]),
        "nvcc_cuda_version": parse_nvcc_release(nvcc["stdout"]) if nvcc["status"] == "ok" else "unavailable",
        "torch": collect_torch_info(),
        "vllm_version": get_package_version("vllm"),
    }


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_gpu_inventory(gpus):
    if not gpus:
        return "# GPU Inventory\n\n未检测到 GPU，或 `nvidia-smi` 查询失败。\n"

    rows = [
        [gpu["index"], gpu["name"], gpu["memory_total_mib"], gpu["driver_version"]]
        for gpu in gpus
    ]
    return (
        "# GPU Inventory\n\n"
        + markdown_table(["index", "name", "memory_total_mib", "driver_version"], rows)
        + "\n"
    )


def render_env_report(env):
    torch_info = env["torch"]
    torch_rows = [
        ["PyTorch", torch_info.get("version", "unavailable")],
        ["torch.cuda.is_available", torch_info.get("cuda_available", False)],
        ["torch CUDA", torch_info.get("torch_cuda_version", "unavailable")],
        ["NCCL", torch_info.get("nccl_version", "unavailable")],
        ["NCCL source", "PyTorch bundled/runtime"],
        ["vLLM", env["vllm_version"]],
    ]
    system_rows = [
        ["collected_at", env["collected_at"]],
        ["hostname", env["hostname"]],
        ["OS", env["system"]["os"]],
        ["kernel", env["system"]["kernel"]],
        ["Python", env["system"]["python"]],
        ["CONDA_DEFAULT_ENV", env["system"]["conda_default_env"] or "not set"],
        ["Driver CUDA", env["driver_cuda_version"]],
        ["nvcc CUDA", env["nvcc_cuda_version"]],
        ["nvidia-smi path", env.get("command_paths", {}).get("nvidia-smi", "unknown")],
        ["nvcc path", env.get("command_paths", {}).get("nvcc", "unknown")],
        ["nccl command", env.get("command_paths", {}).get("nccl", "unknown")],
    ]
    device_rows = [
        [
            dev["index"],
            dev["name"],
            dev["total_memory_gib"],
            dev["compute_capability"],
        ]
        for dev in torch_info.get("devices", [])
    ]
    if not device_rows:
        device_section = "PyTorch 未检测到 CUDA 设备。\n"
    else:
        device_section = markdown_table(["index", "name", "memory_gib", "compute_capability"], device_rows) + "\n"

    return (
        "# Day 03 Environment Report\n\n"
        "## 系统与工具版本\n\n"
        + markdown_table(["项目", "实际结果"], system_rows)
        + "\n\n## PyTorch / NCCL / vLLM\n\n"
        + markdown_table(["项目", "实际结果"], torch_rows)
        + "\n\n说明：NCCL 通常没有 `nccl --version` 这个通用命令；这里的 NCCL 版本来自 `torch.cuda.nccl.version()`。\n"
        + "\n\n## PyTorch CUDA Devices\n\n"
        + device_section
        + "\n## 原始命令状态\n\n"
        + markdown_table(
            ["命令", "status", "returncode"],
            [
                ["nvidia-smi query", env["commands"]["nvidia_smi_query"]["status"], env["commands"]["nvidia_smi_query"]["returncode"]],
                ["nvidia-smi", env["commands"]["nvidia_smi"]["status"], env["commands"]["nvidia_smi"]["returncode"]],
                ["nvcc --version", env["commands"]["nvcc"]["status"], env["commands"]["nvcc"]["returncode"]],
            ],
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Collect AI Infra stage-0 environment measurements.")
    parser.add_argument("--out-dir", default=".", help="Repository root for generated reports.")
    args = parser.parse_args()

    root = Path(args.out_dir)
    (root / "benchmarks").mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)

    env = collect_environment()
    (root / "benchmarks" / "gpu_inventory.md").write_text(
        render_gpu_inventory(env["gpu_inventory"]),
        encoding="utf-8",
    )
    (root / "reports" / "day03_env_report.md").write_text(
        render_env_report(env),
        encoding="utf-8",
    )
    (root / "benchmarks" / "env_snapshot.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(env, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
