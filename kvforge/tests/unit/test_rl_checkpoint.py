import torch
from torch import nn

from kvforge.rl.checkpoint import load_rl_checkpoint, save_rl_checkpoint


def test_rl_checkpoint_restores_adapter_and_optimizer(tmp_path) -> None:
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    original = model.weight.detach().clone()
    metadata = save_rl_checkpoint(
        tmp_path / "step-1",
        model=model,
        optimizer=optimizer,
        step=1,
        policy_state={"policy_version": 1},
    )
    with torch.no_grad():
        model.weight.add_(5)
    audit = load_rl_checkpoint(tmp_path / "step-1", model=model, optimizer=optimizer)
    torch.testing.assert_close(model.weight, original)
    assert audit["hash_match"]
    assert audit["trainable_parameter_hash"] == metadata["trainable_parameter_hash"]
