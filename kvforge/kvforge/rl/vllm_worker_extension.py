"""Read-only vLLM Worker extension used for receiver-side weight verification."""

from __future__ import annotations

import hashlib
import json

import torch

from kvforge.rl.lora_sync import hash_named_tensors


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

    def kvforge_lora_hash(self, adapter_id: str) -> dict[str, object]:
        """Hash the receiver's registered, packed LoRA state by integer id."""

        model = self.get_model()
        manager = getattr(model, "lora_manager", None)
        if manager is None:
            raise RuntimeError("vLLM model has no LoRA manager; start with --enable-lora")
        numeric_id = int(adapter_id)
        adapter = manager.get_adapter(numeric_id)
        if adapter is None:
            raise KeyError(f"LoRA adapter id {numeric_id} is not registered")

        weights: list[tuple[str, torch.Tensor]] = []
        module_entries = 0
        for module_name, layer in sorted(adapter.loras.items()):
            lora_a = layer.lora_a
            lora_b = layer.lora_b
            if isinstance(lora_a, list):
                if not isinstance(lora_b, list) or len(lora_a) != len(lora_b):
                    raise RuntimeError(f"invalid packed LoRA pair for {module_name}")
                for index, (a_tensor, b_tensor) in enumerate(zip(lora_a, lora_b)):
                    if a_tensor is None and b_tensor is None:
                        continue
                    if a_tensor is None or b_tensor is None:
                        raise RuntimeError(
                            f"incomplete packed LoRA slice {module_name}[{index}]"
                        )
                    prefix = f"{module_name}.slice_{index}"
                    weights.extend(
                        [
                            (f"{prefix}.lora_A", a_tensor),
                            (f"{prefix}.lora_B", b_tensor),
                        ]
                    )
                    module_entries += 1
            else:
                if lora_a is None or lora_b is None or isinstance(lora_b, list):
                    raise RuntimeError(f"incomplete LoRA pair for {module_name}")
                weights.extend(
                    [
                        (f"{module_name}.lora_A", lora_a),
                        (f"{module_name}.lora_B", lora_b),
                    ]
                )
                module_entries += 1
        result = hash_named_tensors(weights)
        return {
            **result,
            "adapter_id": numeric_id,
            "module_entries": module_entries,
            "device": str(weights[0][1].device) if weights else "none",
        }
