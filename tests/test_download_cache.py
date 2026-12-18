from marketgnn.data.download import price_cache_key as key


def test_same_args_same_key_and_order_independent():
    assert key(["A", "B"], "2014-01-01", "2024-12-31") == key(["B", "A"], "2014-01-01", "2024-12-31")


def test_different_args_different_keys():
    base = key(["A", "B"], "2014-01-01", "2024-12-31")
    assert key(["A", "C"], "2014-01-01", "2024-12-31") != base
    assert key(["A", "B"], "2015-01-01", "2024-12-31") != base
    assert key(["A", "B"], "2014-01-01", "2023-12-31") != base
    assert key(["A", "B"], "2014-01-01", "2024-12-31", "QQQ") != base
