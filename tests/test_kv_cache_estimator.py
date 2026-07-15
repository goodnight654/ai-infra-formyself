from scripts.estimate_kv_cache import kv_cache_bytes


def test_kv_cache_formula() -> None:
    assert kv_cache_bytes(
        layers=2, tokens=4, kv_heads=2, head_dim=8, batch=3, dtype_bytes=2
    ) == 2 * 2 * 4 * 2 * 8 * 3 * 2
