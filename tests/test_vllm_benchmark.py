import math

from inference.vllm_bench import run_benchmark as MODULE

def test_percentile_interpolates() -> None:
    assert MODULE.percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert MODULE.percentile([1.0, 3.0], 0.5) == 2.0
    assert math.isnan(MODULE.percentile([], 0.95))


def test_itl_and_tpot() -> None:
    result = MODULE.RequestResult(
        latency_s=0.5,
        ttft_s=0.1,
        output_tokens=5,
        token_times=[0.1, 0.2, 0.3, 0.4, 0.5],
    )
    assert math.isclose(MODULE.mean_itl(result), 0.1)
    assert math.isclose(MODULE.tpot(result), 0.1)
