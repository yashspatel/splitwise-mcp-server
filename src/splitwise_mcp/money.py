"""Splitting money exactly. Pure functions: no network, no floats in the arithmetic.

Anything that does not add up is an error. It is never adjusted silently, because
"adjusting" means charging someone an amount nobody agreed to.
"""

from collections.abc import Sequence
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from typing import Literal

SplitMethod = Literal["equal", "percent", "exact", "shares"]

# ISO 4217 currencies without a minor unit.
ZERO_DECIMAL = frozenset(
    {"BIF", "CLP", "DJF", "GNF", "ISK", "JPY", "KMF", "KRW", "PYG"}
    | {"RWF", "UGX", "VND", "VUV", "XAF", "XOF", "XPF"}
)


class SplitError(ValueError):
    """The requested split is not possible. The message is safe to show to the user."""


def smallest_unit(currency: str) -> Decimal:
    return Decimal("1") if currency.upper() in ZERO_DECIMAL else Decimal("0.01")


def to_amount(value: float | str | Decimal, currency: str, what: str = "amount") -> Decimal:
    """Convert to an exact, non-negative amount, refusing fractions of a cent."""
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise SplitError(f"The {what} is not a number: {value}") from None
    if not amount.is_finite() or amount < 0:
        raise SplitError(f"The {what} must be zero or more, not {value}.")
    unit = smallest_unit(currency)
    if amount % unit:
        raise SplitError(f"The {what} {value} is more precise than {currency} allows ({unit}).")
    return amount.quantize(unit)


def allocate(total: Decimal, weights: Sequence[Decimal], unit: Decimal) -> list[Decimal]:
    """Divide total by weight. Leftover cents go to the largest remainders, first come first."""
    weight_sum = sum(weights, Decimal(0))
    if weight_sum <= 0:
        raise SplitError("At least one person must have a share above zero.")
    raw = [total * weight / weight_sum for weight in weights]
    parts = [(part / unit).to_integral_value(ROUND_FLOOR) * unit for part in raw]
    leftover = int((total - sum(parts, Decimal(0))) / unit)
    by_remainder = sorted(range(len(raw)), key=lambda i: parts[i] - raw[i])
    for i in by_remainder[:leftover]:
        parts[i] += unit
    return parts


def split(
    total: Decimal, method: SplitMethod, values: Sequence[float | None], currency: str
) -> list[Decimal]:
    """Return what each person owes. The result always sums to total exactly."""
    if not values:
        raise SplitError("Name at least one person to split between.")
    unit = smallest_unit(currency)

    if method == "equal":
        if any(value is not None for value in values):
            raise SplitError("An equal split takes no values. Use percent, exact or shares.")
        return allocate(total, [Decimal(1)] * len(values), unit)

    if any(value is None for value in values):
        raise SplitError(f"A split by {method} needs a value for every person.")

    if method == "exact":
        parts = [to_amount(value, currency, "share") for value in values]
        if sum(parts) != total:
            raise SplitError(f"The shares add up to {sum(parts)}, but the cost is {total}.")
        return parts

    weights = [Decimal(str(value)) for value in values]
    if any(not weight.is_finite() or weight < 0 for weight in weights):
        raise SplitError("Shares cannot be negative.")
    if method == "percent" and abs(sum(weights) - 100) > Decimal("0.01"):
        raise SplitError(f"The percentages add up to {sum(weights)}, not 100.")
    return allocate(total, weights, unit)
