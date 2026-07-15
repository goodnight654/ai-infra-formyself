"""Asynchronous request-aligned NVML sampling."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NvmlSample:
    monotonic_offset_s: float
    gpu_index: int
    uuid: str
    memory_used_bytes: int
    memory_total_bytes: int
    gpu_utilization_percent: int
    memory_utilization_percent: int
    power_watts: float
    temperature_c: int
    sm_clock_mhz: int
    memory_clock_mhz: int


class NvmlMonitor:
    def __init__(self, interval_sec: float = 0.1) -> None:
        self.interval_sec = interval_sec
        self.samples: list[NvmlSample] = []

    async def run(self, stop: asyncio.Event) -> None:
        import pynvml

        pynvml.nvmlInit()
        handles = [
            pynvml.nvmlDeviceGetHandleByIndex(index)
            for index in range(pynvml.nvmlDeviceGetCount())
        ]
        started = time.perf_counter()
        try:
            while not stop.is_set():
                offset = time.perf_counter() - started
                for index, handle in enumerate(handles):
                    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    uuid = pynvml.nvmlDeviceGetUUID(handle)
                    if isinstance(uuid, bytes):
                        uuid = uuid.decode()
                    self.samples.append(
                        NvmlSample(
                            monotonic_offset_s=offset,
                            gpu_index=index,
                            uuid=str(uuid),
                            memory_used_bytes=int(memory.used),
                            memory_total_bytes=int(memory.total),
                            gpu_utilization_percent=int(utilization.gpu),
                            memory_utilization_percent=int(utilization.memory),
                            power_watts=pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                            temperature_c=int(
                                pynvml.nvmlDeviceGetTemperature(
                                    handle,
                                    pynvml.NVML_TEMPERATURE_GPU,
                                )
                            ),
                            sm_clock_mhz=int(
                                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                            ),
                            memory_clock_mhz=int(
                                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                            ),
                        )
                    )
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
                except TimeoutError:
                    pass
        finally:
            pynvml.nvmlShutdown()

    def as_dicts(self) -> list[dict[str, object]]:
        return [asdict(sample) for sample in self.samples]

