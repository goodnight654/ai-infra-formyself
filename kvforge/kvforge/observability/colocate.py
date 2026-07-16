"""Phase-aligned NVML evidence and TP worker identity for G09 colocate runs."""

from __future__ import annotations

import hashlib
import json
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class PhaseNvmlSample:
    monotonic_offset_s: float
    gpu_index: int
    uuid: str
    memory_used_bytes: int
    memory_total_bytes: int
    gpu_utilization_percent: int
    memory_utilization_percent: int
    power_watts: float


def combine_tp_worker_hashes(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Create an order-independent digest of the physical TP shard hashes."""

    materialized = [dict(record) for record in records]
    if not materialized:
        raise ValueError("at least one worker hash is required")
    required = {"sha256", "parameter_tensors", "bytes", "device"}
    canonical = []
    for record in materialized:
        missing = required - set(record)
        if missing:
            raise ValueError(f"worker hash is missing {sorted(missing)}")
        sha256 = str(record["sha256"])
        if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
            raise ValueError(f"invalid worker sha256: {sha256!r}")
        canonical.append(
            {
                "device": str(record["device"]),
                "sha256": sha256,
                "parameter_tensors": int(record["parameter_tensors"]),
                "bytes": int(record["bytes"]),
            }
        )
    devices = [record["device"] for record in canonical]
    if len(set(devices)) != len(devices):
        raise ValueError(f"worker devices are not unique: {devices}")
    canonical.sort(key=lambda record: (record["device"], record["sha256"]))
    encoded = json.dumps(
        canonical,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "combined_sha256": hashlib.sha256(encoded).hexdigest(),
        "worker_count": len(canonical),
        "devices": [record["device"] for record in canonical],
        "parameter_tensors_total": sum(record["parameter_tensors"] for record in canonical),
        "bytes_total": sum(record["bytes"] for record in canonical),
        "workers": canonical,
    }


def validate_phase_timeline(
    timeline: Iterable[dict[str, Any]],
    required_phases: Iterable[str],
) -> list[str]:
    """Return explicit timeline violations instead of silently sorting events."""

    materialized = list(timeline)
    failures: list[str] = []
    phases = [str(event.get("phase")) for event in materialized]
    offsets = [float(event.get("monotonic_offset_s", -1.0)) for event in materialized]
    if len(phases) != len(set(phases)):
        failures.append("phase names are not unique")
    missing = [phase for phase in required_phases if phase not in phases]
    if missing:
        failures.append(f"missing phases: {missing}")
    if any(offset < 0 for offset in offsets):
        failures.append("timeline contains a negative offset")
    if any(right <= left for left, right in zip(offsets, offsets[1:])):
        failures.append("timeline offsets are not strictly increasing")
    return failures


class PhaseNvmlMonitor:
    """Sample selected physical GPUs in a thread while subprocess phases run."""

    def __init__(self, gpu_indexes: Iterable[int], interval_sec: float = 0.1) -> None:
        self.gpu_indexes = tuple(int(index) for index in gpu_indexes)
        if not self.gpu_indexes or len(set(self.gpu_indexes)) != len(self.gpu_indexes):
            raise ValueError("gpu_indexes must be a non-empty unique sequence")
        if interval_sec <= 0:
            raise ValueError("interval_sec must be positive")
        self.interval_sec = float(interval_sec)
        self.samples: list[PhaseNvmlSample] = []
        self.timeline: list[dict[str, Any]] = []
        self._started: float | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def start(self) -> "PhaseNvmlMonitor":
        if self._thread is not None:
            raise RuntimeError("NVML monitor is already started")
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, name="g09-nvml", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10):
            raise TimeoutError("NVML monitor did not initialize within 10 seconds")
        if self._error is not None:
            raise RuntimeError("NVML monitor failed to initialize") from self._error
        return self

    @property
    def started_monotonic_s(self) -> float:
        if self._started is None:
            raise RuntimeError("NVML monitor has not started")
        return self._started

    def mark(self, phase: str, **metadata: Any) -> dict[str, Any]:
        if self._started is None:
            raise RuntimeError("NVML monitor has not started")
        if any(event["phase"] == phase for event in self.timeline):
            raise ValueError(f"phase was already marked: {phase}")
        event = {
            "phase": str(phase),
            "monotonic_offset_s": time.perf_counter() - self._started,
            **metadata,
        }
        self.timeline.append(event)
        return event

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            raise TimeoutError("NVML monitor did not stop within 10 seconds")
        self._thread = None
        if self._error is not None:
            raise RuntimeError("NVML monitor failed while sampling") from self._error

    def _run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handles = {
                index: pynvml.nvmlDeviceGetHandleByIndex(index)
                for index in self.gpu_indexes
            }
            self._ready.set()
            try:
                while not self._stop.is_set():
                    assert self._started is not None
                    offset = time.perf_counter() - self._started
                    for index, handle in handles.items():
                        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                        uuid = pynvml.nvmlDeviceGetUUID(handle)
                        if isinstance(uuid, bytes):
                            uuid = uuid.decode()
                        self.samples.append(
                            PhaseNvmlSample(
                                monotonic_offset_s=offset,
                                gpu_index=index,
                                uuid=str(uuid),
                                memory_used_bytes=int(memory.used),
                                memory_total_bytes=int(memory.total),
                                gpu_utilization_percent=int(utilization.gpu),
                                memory_utilization_percent=int(utilization.memory),
                                power_watts=pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                            )
                        )
                    self._stop.wait(self.interval_sec)
            finally:
                pynvml.nvmlShutdown()
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    def as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(sample) for sample in self.samples]

    def phase_statistics(self) -> dict[str, dict[str, dict[str, float | int]]]:
        """Aggregate each marked half-open phase window by physical GPU."""

        output: dict[str, dict[str, dict[str, float | int]]] = {}
        for event_index, event in enumerate(self.timeline):
            start = float(event["monotonic_offset_s"])
            end = (
                float(self.timeline[event_index + 1]["monotonic_offset_s"])
                if event_index + 1 < len(self.timeline)
                else float("inf")
            )
            phase_samples = [
                sample
                for sample in self.samples
                if start <= sample.monotonic_offset_s < end
            ]
            by_gpu: dict[str, dict[str, float | int]] = {}
            for gpu_index in self.gpu_indexes:
                rows = [sample for sample in phase_samples if sample.gpu_index == gpu_index]
                if not rows:
                    continue
                memory = [sample.memory_used_bytes for sample in rows]
                by_gpu[str(gpu_index)] = {
                    "sample_count": len(rows),
                    "memory_used_min_bytes": min(memory),
                    "memory_used_mean_bytes": statistics.fmean(memory),
                    "memory_used_max_bytes": max(memory),
                    "gpu_utilization_max_percent": max(
                        sample.gpu_utilization_percent for sample in rows
                    ),
                    "power_max_watts": max(sample.power_watts for sample in rows),
                }
            output[str(event["phase"])] = by_gpu
        return output
