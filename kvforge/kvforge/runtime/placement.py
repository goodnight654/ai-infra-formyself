"""Hardware-aware placement descriptions used by the runtime and reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class PlacementDecision:
    mode: str
    replicas: int
    tensor_parallel_size: int
    gpu_assignments: tuple[tuple[int, ...], ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def decide_placement(config: RuntimeConfig) -> PlacementDecision:
    serve = config.serve
    if serve.parallel_mode == "single":
        return PlacementDecision(
            mode="single",
            replicas=1,
            tensor_parallel_size=1,
            gpu_assignments=((serve.cuda_devices[0],),),
            reason="explicit single-replica configuration",
        )
    if serve.parallel_mode == "tp":
        devices = tuple(serve.cuda_devices[: serve.tensor_parallel_size])
        return PlacementDecision(
            mode="tp",
            replicas=1,
            tensor_parallel_size=serve.tensor_parallel_size,
            gpu_assignments=(devices,),
            reason="model or experiment explicitly requests tensor parallelism",
        )
    return PlacementDecision(
        mode="dp",
        replicas=serve.data_parallel_size,
        tensor_parallel_size=1,
        gpu_assignments=tuple((device,) for device in serve.cuda_devices),
        reason="independent replicas avoid layer-wise TP communication",
    )

