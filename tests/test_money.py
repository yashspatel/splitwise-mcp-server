import random
from decimal import Decimal as D

import pytest

from splitwise_mcp.money import SplitError, split, to_amount


@pytest.mark.parametrize(
    ("total", "method", "values", "currency", "expected"),
    [
        ("90.00", "equal", [None] * 3, "EUR", ["30.00", "30.00", "30.00"]),
        ("100.00", "equal", [None] * 3, "EUR", ["33.34", "33.33", "33.33"]),
        ("0.01", "equal", [None] * 2, "EUR", ["0.01", "0.00"]),
        ("100", "equal", [None] * 3, "JPY", ["34", "33", "33"]),
        ("1200.00", "percent", [50, 30, 20], "EUR", ["600.00", "360.00", "240.00"]),
        ("10.00", "percent", [33.33, 33.33, 33.34], "EUR", ["3.33", "3.33", "3.34"]),
        ("30.00", "exact", [10, 20], "EUR", ["10.00", "20.00"]),
        ("0.30", "exact", [0.1, 0.2], "EUR", ["0.10", "0.20"]),
        ("90.00", "shares", [2, 1], "EUR", ["60.00", "30.00"]),
    ],
)
def test_split(total, method, values, currency, expected):
    assert split(D(total), method, values, currency) == [D(part) for part in expected]


@pytest.mark.parametrize(
    ("method", "values", "message"),
    [
        ("exact", [10, 15], "add up to 25.00, but the cost is 30.00"),
        ("exact", [-10, 40], "zero or more"),
        ("percent", [50, 40], "add up to 90, not 100"),
        ("percent", [150, -50], "negative"),
        ("shares", [0, 0], "above zero"),
        ("shares", [float("nan"), 1], "negative"),
        ("percent", [50, None], "needs a value"),
        ("equal", [10, 20], "takes no values"),
        ("equal", [], "at least one"),
    ],
)
def test_impossible_splits_are_refused(method, values, message):
    with pytest.raises(SplitError, match=message):
        split(D("30.00"), method, values, "EUR")


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1, 1.005])
def test_bad_amounts_are_refused(value):
    with pytest.raises(SplitError):
        to_amount(value, "EUR")


def test_every_split_adds_up_and_is_fair_to_one_cent():
    rng = random.Random(7)
    for _ in range(5000):
        total = D(rng.randint(1, 10**7)) / 100
        weights = [rng.randint(0, 50) for _ in range(rng.randint(1, 9))] + [1]
        parts = split(total, "shares", weights, "EUR")
        assert sum(parts) == total
        for part, weight in zip(parts, weights, strict=True):
            assert part >= 0
            assert abs(part - total * weight / sum(weights)) < D("0.01")
