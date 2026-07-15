"""Read-only vLLM Worker extension used for receiver-side weight verification."""

from __future__ import annotations

import hashlib
import json

import torch


class KVForgeWorkerExtension:
    def kvforge_parameter_hash(self) -> dict[str, object]:
        """Hash every physical worker parameter without returning model data."""

        model = self.get_model()
        digest = hashlib.sha256()
        count = 0
        total_bytes = 0
        for name, tensor in sorted(model.named_parameters(), key=lambda item: item[0]):
            contiguous = tensor.detach().cpu().contiguous()
            raw = contiguous.view(torch.uint8).numpy().tobytes()
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(contiguous.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
            digest.update(b"\0")
            digest.update(raw)
            count += 1
            total_bytes += len(raw)
        return {
            "sha256": digest.hexdigest(),
            "parameter_tensors": count,
            "bytes": total_bytes,
            "device": str(torch.accelerator.current_device_index()),
        }
