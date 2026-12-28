"""Finding out whether a line from a note is already in Splitwise."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from .people import normalize
from .plans import Plan, shares_of

CENT = Decimal("0.01")
UNDATED = timedelta(days=45)  # How far back to look when the note has no dates.


@dataclass
class Match:
    """An expense that resembles a plan, and in which ways."""

    expense: dict[str, Any]
    cost: bool
    split: bool
    name: bool
    near: bool

    @property
    def score(self) -> int:
        return 4 * self.cost + 3 * self.split + 2 * self.name + self.near

    @property
    def status(self) -> str:
        if self.cost and self.split:
            return "entered" if self.name else "maybe_entered"
        return "different_split" if self.cost and self.name else "missing"


def compare(plan: Plan, expense: dict[str, Any]) -> Match | None:
    """Compare one plan with one expense. None if they have nothing in common."""
    if expense.get("payment") or expense.get("deleted_at"):
        return None
    if plan.fields["currency_code"] != expense["currency_code"]:
        return None
    if "group_id" in plan.fields and plan.fields["group_id"] != expense.get("group_id"):
        return None
    match = Match(
        expense,
        cost=Decimal(plan.fields["cost"]) == Decimal(expense["cost"]),
        split=_same_shares(plan, expense),
        name=_alike(plan.fields["description"], expense["description"]),
        near=plan.fields["date"][:10] == (expense.get("date") or "")[:10],
    )
    return match if match.name or (match.cost and match.split) else None


def pair_up(plans: list[Plan], expenses: list[dict[str, Any]]) -> list[Match | None]:
    """Give each plan its best match. An expense counts for one plan only, so two equal bills
    in a note need two expenses in Splitwise."""
    options = [
        (match.score, index, match)
        for index, plan in enumerate(plans)
        for expense in expenses
        if (match := compare(plan, expense))
    ]
    options.sort(key=lambda option: (-option[0], option[1]))
    found: list[Match | None] = [None] * len(plans)
    used: set[int] = set()
    for _, index, match in options:
        if found[index] is None and match.expense["id"] not in used:
            found[index] = match
            if match.status != "missing":  # A mere name match doesn't use up the expense.
                used.add(match.expense["id"])
    return found


def window(plans: list[Plan], margin: int) -> tuple[date, date]:
    """The days to search. Undated lines were planned for today, but may be entered earlier."""
    days = [date.fromisoformat(plan.fields["date"][:10]) for plan in plans]
    first = [
        day - (timedelta(days=margin) if plan.day_given else UNDATED)
        for day, plan in zip(days, plans, strict=True)
    ]
    return min(first), max(days) + timedelta(days=margin)


def is_repeat(plan: Plan, match: Match, margin: int) -> bool:
    """Whether to warn before saving. A dated bill of the same size last month is not a repeat."""
    if match.status not in ("entered", "different_split"):
        return False
    planned = date.fromisoformat(plan.fields["date"][:10])
    entered = date.fromisoformat((match.expense.get("date") or plan.fields["date"])[:10])
    return not plan.day_given or abs(planned - entered) <= timedelta(days=margin)


def _same_shares(plan: Plan, expense: dict[str, Any]) -> bool:
    other = shares_of(expense)
    mine = {person: amounts for person, amounts in plan.shares.items() if any(amounts)}
    return mine.keys() == other.keys() and all(
        paid == other[person][0] and abs(owes - other[person][1]) <= CENT
        for person, (paid, owes) in mine.items()
    )


def _alike(one: str, two: str) -> bool:
    first, second = normalize(one), normalize(two)
    words = {word for word in first.split() if len(word) > 3} & set(second.split())
    return bool(words) or SequenceMatcher(None, first, second).ratio() >= 0.7
