import math

import pytest

from scripts import speculative_decoding_math as spec


def test_acceptance_and_residual_distribution() -> None:
    target = [0.6, 0.3, 0.1]
    draft = [0.5, 0.2, 0.3]

    assert math.isclose(spec.acceptance_probability(target, draft), 0.8)
    assert spec.residual_distribution(target, draft) == pytest.approx([0.5, 0.5, 0.0])


def test_correction_recovers_target_distribution() -> None:
    target = [0.6, 0.3, 0.1]
    draft = [0.5, 0.2, 0.3]

    assert spec.corrected_output_distribution(target, draft) == pytest.approx(target)


def test_expected_tokens_and_idealized_speedup() -> None:
    expected = 1.0 + 0.8 + 0.8**2 + 0.8**3 + 0.8**4
    assert math.isclose(spec.expected_tokens_per_round(0.8, 4), expected)
    assert math.isclose(spec.idealized_speedup(0.8, 4, 0.05), expected / 1.2)
    assert spec.expected_tokens_per_round(1.0, 4) == 5.0


@pytest.mark.parametrize(
    ("acceptance_rate", "draft_tokens", "draft_cost_ratio"),
    [(-0.1, 4, 0.05), (1.1, 4, 0.05), (0.8, 0, 0.05), (0.8, 4, -0.1)],
)
def test_invalid_speed_inputs(
    acceptance_rate: float, draft_tokens: int, draft_cost_ratio: float
) -> None:
    with pytest.raises(ValueError):
        spec.idealized_speedup(acceptance_rate, draft_tokens, draft_cost_ratio)


def test_distribution_validation() -> None:
    with pytest.raises(ValueError):
        spec.acceptance_probability([0.4, 0.4], [0.5, 0.5])
    with pytest.raises(ValueError):
        spec.acceptance_probability([0.5, 0.5], [1.0])
