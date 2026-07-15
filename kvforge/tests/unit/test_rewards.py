import pytest

from kvforge.rl.rewards import RewardInput, extract_answer, score_completion


def test_extract_answer_prefers_tag_then_numeric_fallback() -> None:
    assert extract_answer("work <answer> 42 </answer>") == "42"
    assert extract_answer("first 3 then 7") == "7"


def test_reward_plugins_are_deterministic_and_composable() -> None:
    value = RewardInput("2+3", "<answer>5</answer>", "<answer>5</answer>")
    total, components = score_completion(
        value,
        {
            "exact_answer": 2.0,
            "strict_answer_format": 0.5,
            "numeric_proximity": 0.5,
            "concise_answer": 0.1,
        },
    )
    assert components == {
        "exact_answer": 1.0,
        "strict_answer_format": 1.0,
        "numeric_proximity": 1.0,
        "concise_answer": 1.0,
    }
    assert total == pytest.approx(3.1)


def test_unknown_reward_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown reward"):
        score_completion(RewardInput("", "", ""), {"mystery": 1.0})
