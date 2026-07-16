from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from torch import nn

from kvforge.rl.lora_sync import (
    export_peft_adapter,
    hash_named_tensors,
    vllm_receiver_adapter_hash,
    vllm_receiver_adapter_state,
)
from kvforge.rl.vllm_worker_extension import KVForgeWorkerExtension
from kvforge.rl.weight_sync import (
    VLLMControlClient,
    WeightSynchronizer,
    merged_hf_state,
    parameter_hash,
    vllm_canonical_state,
)
from kvforge.train.lora import inject_lora


class TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 2, bias=False)
        self.v_proj = nn.Linear(4, 2, bias=False)


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = TinyAttention()
        self.mlp = TinyMLP()


def test_merged_and_vllm_canonical_state_pack_projections() -> None:
    model = TinyModel()
    inject_lora(model, targets=("q_proj", "v_proj"), rank=2, alpha=2, dropout=0)
    merged = merged_hf_state(model)
    assert "attn.q_proj.weight" in merged
    assert not any("lora_" in name or ".base." in name for name in merged)
    canonical = vllm_canonical_state(model)
    assert canonical["attn.qkv_proj.weight"].shape == (8, 4)
    assert canonical["mlp.gate_up_proj.weight"].shape == (16, 4)
    first = parameter_hash(canonical.items())
    second = parameter_hash(reversed(list(canonical.items())))
    assert first == second


def test_peft_export_and_vllm_receiver_hash_are_canonical(tmp_path: Path) -> None:
    model = TinyModel()
    inject_lora(model, targets=("q_proj", "v_proj"), rank=2, alpha=4, dropout=0)
    with torch.no_grad():
        model.attn.q_proj.lora_A.fill_(0.25)
        model.attn.q_proj.lora_B.fill_(0.5)
        model.attn.v_proj.lora_A.fill_(-0.125)
        model.attn.v_proj.lora_B.fill_(0.75)

    exported = export_peft_adapter(
        model,
        tmp_path / "adapter",
        base_model_name_or_path="test/base",
    )
    config = __import__("json").loads(exported.config_path.read_text(encoding="utf-8"))
    assert config["r"] == 2
    assert config["lora_alpha"] == 4
    assert config["target_modules"] == ["q_proj", "v_proj"]
    with safe_open(exported.tensor_path, framework="pt") as handle:
        assert sorted(handle.keys()) == [
            "base_model.model.attn.q_proj.lora_A.weight",
            "base_model.model.attn.q_proj.lora_B.weight",
            "base_model.model.attn.v_proj.lora_A.weight",
            "base_model.model.attn.v_proj.lora_B.weight",
        ]
    assert exported.tensor_payload_bytes == sum(
        parameter.numel() * parameter.element_size()
        for name, parameter in model.named_parameters()
        if name.endswith(("lora_A", "lora_B"))
    )

    state = vllm_receiver_adapter_state(model, dtype="bfloat16")
    assert list(state) == [
        "attn.qkv_proj.slice_0.lora_A",
        "attn.qkv_proj.slice_0.lora_B",
        "attn.qkv_proj.slice_2.lora_A",
        "attn.qkv_proj.slice_2.lora_B",
    ]
    assert state["attn.qkv_proj.slice_0.lora_B"].dtype == torch.bfloat16
    assert torch.equal(
        state["attn.qkv_proj.slice_0.lora_B"],
        model.attn.q_proj.lora_B.to(torch.bfloat16).mul(2),
    )
    assert vllm_receiver_adapter_hash(model, dtype="bfloat16") == hash_named_tensors(
        state.items()
    )


def test_worker_extension_hashes_packed_receiver_adapter() -> None:
    a0 = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    b0 = torch.tensor([[3.0], [4.0]], dtype=torch.bfloat16)
    a2 = torch.tensor([[5.0, 6.0]], dtype=torch.bfloat16)
    b2 = torch.tensor([[7.0], [8.0]], dtype=torch.bfloat16)
    layer = SimpleNamespace(lora_a=[a0, None, a2], lora_b=[b0, None, b2])
    adapter = SimpleNamespace(loras={"attn.qkv_proj": layer})
    manager = SimpleNamespace(get_adapter=lambda adapter_id: adapter if adapter_id == 1 else None)
    model = SimpleNamespace(lora_manager=manager)
    extension = KVForgeWorkerExtension()
    extension.get_model = lambda: model  # type: ignore[attr-defined,method-assign]
    result = extension.kvforge_lora_hash("1")
    expected = hash_named_tensors(
        [
            ("attn.qkv_proj.slice_0.lora_A", a0),
            ("attn.qkv_proj.slice_0.lora_B", b0),
            ("attn.qkv_proj.slice_2.lora_A", a2),
            ("attn.qkv_proj.slice_2.lora_B", b2),
        ]
    )
    assert result["sha256"] == expected["sha256"]
    assert result["module_entries"] == 2
    with pytest.raises(KeyError, match="not registered"):
        extension.kvforge_lora_hash("2")


def test_weight_synchronizer_close_destroys_group_once() -> None:
    calls: list[str] = []
    group = SimpleNamespace(destroy=lambda: calls.append("destroy"))
    synchronizer = WeightSynchronizer(SimpleNamespace(), "nccl")  # type: ignore[arg-type]
    synchronizer._nccl_group = group
    synchronizer.close()
    synchronizer.close()
    assert calls == ["destroy"]
    assert synchronizer._nccl_group is None


def test_vllm_control_client_exposes_distinct_tp_worker_hashes() -> None:
    client = VLLMControlClient("http://127.0.0.1:9999")
    results = [
        {
            "sha256": "a" * 64,
            "parameter_tensors": 10,
            "bytes": 100,
            "device": "0",
        },
        {
            "sha256": "b" * 64,
            "parameter_tensors": 10,
            "bytes": 100,
            "device": "1",
        },
    ]
    client._call = lambda *_args, **_kwargs: ({"results": results}, 0.25)  # type: ignore[method-assign]
    response = client.receiver_hashes()
    assert response == {"results": results, "elapsed_s": 0.25, "workers": 2}
    with pytest.raises(RuntimeError, match="do not agree"):
        client.receiver_hash()


def test_vllm_control_client_validates_sleep_state() -> None:
    client = VLLMControlClient("http://127.0.0.1:9999")
    client._call = lambda *_args, **_kwargs: ({"is_sleeping": True}, 0.5)  # type: ignore[method-assign]
    assert client.is_sleeping() == {"is_sleeping": True, "elapsed_s": 0.5}
    client._call = lambda *_args, **_kwargs: ({"is_sleeping": "yes"}, 0.5)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="unexpected sleep-state"):
        client.is_sleeping()
