"""KV-cache capacity estimation and calibration against vLLM profiling logs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kvforge.models.registry import DTYPE_BYTES, kv_bytes_per_token


_AVAILABLE_RE = re.compile(r"Available KV cache memory:\s*([0-9.]+)\s*GiB")
_CAPACITY_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens")


@dataclass(frozen=True)
class KVBudgetEstimate:
    bytes_per_token: int
    requested_kv_memory_bytes: int
    theoretical_token_capacity: int
    profiled_kv_memory_bytes: int | None
    profiled_token_capacity: int | None
    calibration_ratio: float | None
    effective_token_capacity: int
    max_concurrency: int
    tokens_per_request: int
    safety_factor: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KVBudgetEstimator:
    """Estimate capacity from model dimensions, then calibrate with vLLM output."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "bf16",
        tensor_parallel_size: int = 1,
    ) -> None:
        if tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")
        try:
            element_bytes = DTYPE_BYTES[kv_dtype]
        except KeyError as exc:
            raise ValueError(f"unsupported KV dtype: {kv_dtype}") from exc
        full_bytes = kv_bytes_per_token(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bytes_per_element=element_bytes,
        )
        # Tensor parallelism shards KV heads when the architecture permits it.
        self.bytes_per_token = max(1, full_bytes // tensor_parallel_size)

    @classmethod
    def from_model_manifest(
        cls,
        manifest: dict[str, Any] | Path,
        *,
        kv_dtype: str = "bf16",
        tensor_parallel_size: int = 1,
    ) -> "KVBudgetEstimator":
        if isinstance(manifest, Path):
            manifest = json.loads(manifest.read_text(encoding="utf-8"))
        structure = manifest["structure"]
        return cls(
            num_layers=int(structure["num_hidden_layers"]),
            num_kv_heads=int(structure["num_key_value_heads"]),
            head_dim=int(structure["head_dim"]),
            kv_dtype=kv_dtype,
            tensor_parallel_size=tensor_parallel_size,
        )

    @staticmethod
    def parse_vllm_profile(text: str) -> tuple[int | None, int | None]:
        memory_matches = _AVAILABLE_RE.findall(text)
        capacity_matches = _CAPACITY_RE.findall(text)
        memory_bytes = (
            int(float(memory_matches[-1]) * 1024**3) if memory_matches else None
        )
        token_capacity = (
            int(capacity_matches[-1].replace(",", "")) if capacity_matches else None
        )
        return memory_bytes, token_capacity

    def estimate(
        self,
        *,
        available_memory_bytes: int,
        input_tokens: int,
        output_tokens: int,
        safety_factor: float = 0.90,
        profile_text: str | None = None,
    ) -> KVBudgetEstimate:
        if available_memory_bytes <= 0:
            raise ValueError("available_memory_bytes must be positive")
        if input_tokens <= 0 or output_tokens <= 0:
            raise ValueError("input_tokens and output_tokens must be positive")
        if not 0 < safety_factor <= 1:
            raise ValueError("safety_factor must be in (0, 1]")
        theoretical = available_memory_bytes // self.bytes_per_token
        profiled_memory: int | None = None
        profiled_capacity: int | None = None
        calibration: float | None = None
        if profile_text:
            profiled_memory, profiled_capacity = self.parse_vllm_profile(profile_text)
            if profiled_capacity is not None:
                calibration = profiled_capacity / theoretical
        effective_raw = profiled_capacity if profiled_capacity is not None else theoretical
        effective = int(effective_raw * safety_factor)
        tokens_per_request = input_tokens + output_tokens
        return KVBudgetEstimate(
            bytes_per_token=self.bytes_per_token,
            requested_kv_memory_bytes=available_memory_bytes,
            theoretical_token_capacity=theoretical,
            profiled_kv_memory_bytes=profiled_memory,
            profiled_token_capacity=profiled_capacity,
            calibration_ratio=calibration,
            effective_token_capacity=effective,
            max_concurrency=effective // tokens_per_request,
            tokens_per_request=tokens_per_request,
            safety_factor=safety_factor,
        )
