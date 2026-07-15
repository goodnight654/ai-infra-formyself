import pytest
import torch

from kernels.rmsnorm_triton import rmsnorm_torch, rmsnorm_triton


def test_torch_reference_has_unit_rms_for_unit_weight() -> None:
    x = torch.randn(4, 32)
    output = rmsnorm_torch(x, torch.ones(32))
    rms = output.float().pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [127, 1024, 4096])
def test_triton_matches_reference(hidden: int) -> None:
    x = torch.randn(8, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(rmsnorm_triton(x, weight), rmsnorm_torch(x, weight), rtol=2e-2, atol=2e-2)
