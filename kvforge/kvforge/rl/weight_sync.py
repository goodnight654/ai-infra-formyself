"""vLLM control plane plus NCCL/IPC checkpoint-format weight transfer."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from kvforge.rl.rollout_manager import _json_request
from kvforge.train.lora import LoRALinear


def merged_hf_state(model: nn.Module) -> OrderedDict[str, Tensor]:
    """Materialize checkpoint-format weights with KVForge LoRA merged in."""

    modules = dict(model.named_modules())
    output: OrderedDict[str, Tensor] = OrderedDict()
    for name, value in model.state_dict().items():
        if name.endswith((".lora_A", ".lora_B")):
            continue
        if ".base." in name:
            prefix, suffix = name.rsplit(".base.", 1)
            module = modules[prefix]
            if not isinstance(module, LoRALinear):
                raise TypeError(f"unexpected base module in state: {prefix}")
            target = f"{prefix}.{suffix}"
            if suffix == "weight":
                output[target] = module.merged_weight().detach()
            else:
                output[target] = value.detach()
            continue
        output[name] = value.detach()
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        output.pop("lm_head.weight", None)
    return output


def vllm_canonical_state(model: nn.Module) -> OrderedDict[str, Tensor]:
    """Pack Qwen-style HF projections exactly as a TP=1 vLLM worker stores them."""

    hf = merged_hf_state(model)
    output: OrderedDict[str, Tensor] = OrderedDict()
    consumed: set[str] = set()
    for name in hf:
        if name in consumed:
            continue
        if name.endswith(".q_proj.weight"):
            base = name[: -len("q_proj.weight")]
            keys = [base + suffix for suffix in ("q_proj.weight", "k_proj.weight", "v_proj.weight")]
            if all(key in hf for key in keys):
                output[base + "qkv_proj.weight"] = torch.cat([hf[key] for key in keys], dim=0)
                consumed.update(keys)
                continue
        if name.endswith(".q_proj.bias"):
            base = name[: -len("q_proj.bias")]
            keys = [base + suffix for suffix in ("q_proj.bias", "k_proj.bias", "v_proj.bias")]
            if all(key in hf for key in keys):
                output[base + "qkv_proj.bias"] = torch.cat([hf[key] for key in keys], dim=0)
                consumed.update(keys)
                continue
        if name.endswith(".gate_proj.weight"):
            base = name[: -len("gate_proj.weight")]
            keys = [base + "gate_proj.weight", base + "up_proj.weight"]
            if all(key in hf for key in keys):
                output[base + "gate_up_proj.weight"] = torch.cat([hf[key] for key in keys], dim=0)
                consumed.update(keys)
                continue
        output[name] = hf[name]
        consumed.add(name)
    return output


def parameter_hash(weights: Iterable[tuple[str, Tensor]]) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    for name, tensor in sorted(weights, key=lambda item: item[0]):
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
    return {"sha256": digest.hexdigest(), "parameter_tensors": count, "bytes": total_bytes}


class VLLMControlClient:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[Any, float]:
        return _json_request(method, f"{self.base_url}{path}", payload, self.timeout)

    def pause(self, mode: str = "wait") -> float:
        return self._call("POST", f"/pause?mode={mode}", {})[1]

    def resume(self) -> float:
        return self._call("POST", "/resume", {})[1]

    def reset_prefix_cache(self) -> float:
        return self._call("POST", "/reset_prefix_cache", {})[1]

    def sleep(self, level: int, mode: str = "abort") -> float:
        return self._call("POST", f"/sleep?level={level}&mode={mode}", {})[1]

    def wake(self, tags: tuple[str, ...] = ()) -> float:
        suffix = "" if not tags else "?" + "&".join(f"tags={tag}" for tag in tags)
        return self._call("POST", f"/wake_up{suffix}", {})[1]

    def is_sleeping(self) -> dict[str, Any]:
        body, elapsed = self._call("GET", "/is_sleeping")
        if not isinstance(body, dict) or not isinstance(body.get("is_sleeping"), bool):
            raise RuntimeError(f"unexpected sleep-state response: {body!r}")
        return {"is_sleeping": body["is_sleeping"], "elapsed_s": elapsed}

    def init_ipc(self) -> float:
        return self._call("POST", "/init_weight_transfer_engine", {"init_info": {}})[1]

    def start_weight_update(self) -> float:
        return self._call("POST", "/start_weight_update", {})[1]

    def finish_weight_update(self) -> float:
        return self._call("POST", "/finish_weight_update", {})[1]

    def receiver_hashes(self) -> dict[str, Any]:
        """Return every physical worker hash without assuming replicated weights.

        TP=1 workers hold identical tensors, but TP>1 workers hold different
        parameter shards.  The raw ordered set is therefore the auditable
        identity for tensor-parallel lifecycle checks.
        """

        body, elapsed = self._call(
            "POST", "/collective_rpc", {"method": "kvforge_parameter_hash", "timeout": self.timeout}
        )
        if not isinstance(body, dict):
            raise RuntimeError(f"unexpected collective hash response: {body!r}")
        results = body.get("results")
        if (
            not isinstance(results, list)
            or not results
            or any(not isinstance(result, dict) for result in results)
        ):
            raise RuntimeError(f"unexpected collective hash response: {body}")
        required = {"sha256", "parameter_tensors", "bytes", "device"}
        for result in results:
            missing = required - set(result)
            if missing:
                raise RuntimeError(
                    f"worker hash response is missing {sorted(missing)}: {result}"
                )
        return {"results": results, "elapsed_s": elapsed, "workers": len(results)}

    def receiver_hash(self) -> dict[str, Any]:
        response = self.receiver_hashes()
        results = response["results"]
        first = results[0]
        if any(result != first for result in results[1:]):
            raise RuntimeError("vLLM workers do not agree on parameter hash")
        return {
            **first,
            "elapsed_s": response["elapsed_s"],
            "workers": response["workers"],
        }

    def load_lora_adapter(
        self,
        *,
        name: str,
        path: str,
        load_inplace: bool,
    ) -> dict[str, Any]:
        body, elapsed = self._call(
            "POST",
            "/v1/load_lora_adapter",
            {
                "lora_name": name,
                "lora_path": path,
                "load_inplace": load_inplace,
            },
        )
        if not isinstance(body, str) or not body.startswith("Success:"):
            raise RuntimeError(f"unexpected dynamic LoRA response: {body!r}")
        return {"response": body, "elapsed_s": elapsed}

    def lora_hash(self, adapter_id: int) -> dict[str, Any]:
        body, elapsed = self._call(
            "POST",
            "/collective_rpc",
            {
                "method": "kvforge_lora_hash",
                "args": [str(adapter_id)],
                "timeout": self.timeout,
            },
        )
        results = body["results"]
        if not results or not isinstance(results[0], dict):
            raise RuntimeError(f"unexpected collective LoRA hash response: {body}")
        first = results[0]
        if any(result != first for result in results[1:]):
            raise RuntimeError("vLLM workers do not agree on LoRA adapter hash")
        return {**first, "elapsed_s": elapsed, "workers": len(results)}


@dataclass
class WeightSynchronizer:
    client: VLLMControlClient
    backend: str
    packed: bool = True
    buffer_mib: int = 64
    nccl_master_address: str = "127.0.0.1"
    nccl_master_port: int = 29571
    _nccl_group: Any = None

    def initialize(self) -> float:
        if self.backend == "ipc":
            return self.client.init_ipc()
        if self.backend != "nccl":
            raise ValueError(f"unsupported weight transfer backend: {self.backend}")
        from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

        inference_world_size = int(self.client._call("GET", "/get_world_size")[0]["world_size"])
        world_size = inference_world_size + 1
        error: list[BaseException] = []

        def init_receiver() -> None:
            try:
                self.client._call(
                    "POST",
                    "/init_weight_transfer_engine",
                    {
                        "init_info": {
                            "master_address": self.nccl_master_address,
                            "master_port": self.nccl_master_port,
                            "rank_offset": 1,
                            "world_size": world_size,
                        }
                    },
                )
            except BaseException as exc:  # propagate across the thread boundary
                error.append(exc)

        started = time.perf_counter()
        thread = threading.Thread(target=init_receiver, daemon=True)
        thread.start()
        self._nccl_group = NCCLWeightTransferEngine.trainer_init(
            {
                "master_address": self.nccl_master_address,
                "master_port": self.nccl_master_port,
                "world_size": world_size,
            }
        )
        thread.join(timeout=self.client.timeout)
        if thread.is_alive():
            raise TimeoutError("vLLM NCCL receiver initialization timed out")
        if error:
            raise RuntimeError("vLLM NCCL receiver initialization failed") from error[0]
        return time.perf_counter() - started

    def close(self) -> None:
        """Release a trainer-side NCCL communicator between fresh servers."""

        if self._nccl_group is not None:
            destroy = getattr(self._nccl_group, "destroy", None)
            if destroy is not None:
                destroy()
            self._nccl_group = None

    def send(self, weights: OrderedDict[str, Tensor]) -> dict[str, float]:
        start_s = self.client.start_weight_update()
        started = time.perf_counter()
        configured_buffer_bytes = self.buffer_mib * 1024**2
        largest_tensor_bytes = max(tensor.numel() * tensor.element_size() for tensor in weights.values())
        # A packed chunk may be bounded, but no implementation can split one
        # physical tensor across buffers. vLLM IPC rejects undersized buffers;
        # NCCL accepts them with an avoidable warning.
        effective_buffer_bytes = max(configured_buffer_bytes, largest_tensor_bytes)
        if self.backend == "ipc":
            from vllm.distributed.weight_transfer.ipc_engine import (
                IPCTrainerSendWeightsArgs,
                IPCWeightTransferEngine,
            )

            args = IPCTrainerSendWeightsArgs(
                send_mode="http",
                url=self.client.base_url,
                packed=self.packed,
                packed_buffer_size_bytes=effective_buffer_bytes,
            )
            IPCWeightTransferEngine.trainer_send_weights(iter(weights.items()), args)
        else:
            from vllm.distributed.weight_transfer.nccl_engine import (
                NCCLTrainerSendWeightsArgs,
                NCCLWeightTransferEngine,
            )

            names = list(weights)
            payload = {
                "update_info": {
                    "names": names,
                    "dtype_names": [str(weights[name].dtype).split(".")[-1] for name in names],
                    "shapes": [list(weights[name].shape) for name in names],
                    "packed": self.packed,
                    "packed_buffer_size_bytes": effective_buffer_bytes,
                    "packed_num_buffers": 2,
                }
            }
            error: list[BaseException] = []

            def receive() -> None:
                try:
                    self.client._call("POST", "/update_weights", payload)
                except BaseException as exc:
                    error.append(exc)

            receiver_thread = threading.Thread(target=receive, daemon=True)
            receiver_thread.start()
            args = NCCLTrainerSendWeightsArgs(
                group=self._nccl_group,
                packed=self.packed,
                packed_buffer_size_bytes=effective_buffer_bytes,
                packed_num_buffers=2,
            )
            producer_error: list[BaseException] = []

            def produce() -> None:
                try:
                    NCCLWeightTransferEngine.trainer_send_weights(
                        iter(weights.items()), args
                    )
                except BaseException as exc:
                    producer_error.append(exc)

            # A failed receiver (for example an allocation failure) can stop
            # participating in NCCL while the sender is blocked in broadcast.
            # Keep the native producer in a daemon thread so the control-plane
            # HTTP error or the explicit timeout can unwind the worker and
            # preserve evidence instead of hanging the experiment forever.
            producer_thread = threading.Thread(target=produce, daemon=True)
            producer_thread.start()
            deadline = time.monotonic() + self.client.timeout
            while producer_thread.is_alive():
                producer_thread.join(timeout=0.05)
                if error:
                    raise RuntimeError(
                        "vLLM NCCL update receiver failed while sender was active"
                    ) from error[0]
                if time.monotonic() >= deadline:
                    raise TimeoutError("vLLM NCCL update sender timed out")
            if producer_error:
                raise RuntimeError("vLLM NCCL update sender failed") from producer_error[0]
            remaining = max(0.0, deadline - time.monotonic())
            receiver_thread.join(timeout=remaining)
            if receiver_thread.is_alive():
                raise TimeoutError("vLLM NCCL update receiver timed out")
            if error:
                raise RuntimeError("vLLM NCCL update receiver failed") from error[0]
        transfer_s = time.perf_counter() - started
        finish_s = self.client.finish_weight_update()
        return {
            "start_s": start_s,
            "transfer_s": transfer_s,
            "finish_s": finish_s,
            "configured_buffer_bytes": float(configured_buffer_bytes),
            "effective_buffer_bytes": float(effective_buffer_bytes),
            "largest_tensor_bytes": float(largest_tensor_bytes),
        }
