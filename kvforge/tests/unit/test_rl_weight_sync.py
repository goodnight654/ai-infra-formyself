from torch import nn

from kvforge.rl.weight_sync import merged_hf_state, parameter_hash, vllm_canonical_state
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
