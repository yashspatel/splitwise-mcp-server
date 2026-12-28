"""Turning requests into plans: the text a person approves, and the fields Splitwise receives."""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

from .money import SplitError, SplitMethod, smallest_unit, split, to_amount
from .people import MatchError, Person, clean, find_category, find_group, find_person

Kind = Literal["create", "update", "delete", "restore"]
Repeat = Literal["never", "weekly", "fortnightly", "monthly", "yearly"]
Shares = dict[int, tuple[Decimal, Decimal]]  # Person id: (paid, owes)


# --- What the model sends ------------------------------------------------------------------


class Share(BaseModel):
    person: str = Field(
        description="First name, full name, remembered initial, id, or 'me' for the user"
    )
    value: float | None = Field(
        None, description="Percent, exact amount or number of shares. Leave out if equal."
    )


class Payer(BaseModel):
    person: str = Field(
        description="First name, full name, remembered initial, id, or 'me' for the user"
    )
    amount: float | None = Field(None, description="Leave out if this person paid everything")


class Extras(BaseModel):
    category: str | None = Field(
        None, description="A Splitwise category, like 'Groceries', 'Dining out' or 'Rent'"
    )
    repeat: Repeat | None = Field(None, description="Only if the user asked for a repeating bill")
    note: str | None = Field(
        None,
        max_length=500,
        description="Kept with the expense, where everyone sharing it can read it. When working "
        "from a note, copy the original line here.",
    )


class NewExpense(Extras):
    description: str = Field(min_length=1, max_length=200)
    cost: float = Field(gt=0, description="The whole bill")
    split_between: list[Share] = Field(
        min_length=1, description="Everyone who owes a part. Include 'me' if the user does."
    )
    split_method: SplitMethod = "equal"
    paid_by: list[Payer] | None = Field(
        None, min_length=1, description="Who paid. Leave out if the user paid everything."
    )
    currency: str | None = Field(
        None, pattern="^[A-Za-z]{3}$", description="Like EUR. Default: the user's currency."
    )
    group: str | None = Field(None, description="Group name or id")
    day: date | None = Field(None, description="Default: today")


class Change(Extras):
    expense_id: int
    action: Literal["update", "delete", "restore"] = "update"
    description: str | None = Field(None, min_length=1, max_length=200)
    cost: float | None = Field(None, gt=0)
    split_between: list[Share] | None = Field(
        None, min_length=1, description="Everyone who owes a part after the change"
    )
    split_method: SplitMethod = "equal"
    paid_by: list[Payer] | None = Field(None, min_length=1)
    day: date | None = None


# --- What the server works out -------------------------------------------------------------


@dataclass
class Plan:
    """One change, fully worked out."""

    title: str
    lines: list[str]
    fields: dict[str, Any] = field(default_factory=dict)
    kind: Kind = "create"
    expense_id: int | None = None
    version: tuple[Any, ...] | None = None  # The expense as it was when previewed.
    before: dict[str, Any] = field(default_factory=dict)  # Old fields, to undo an update.
    undoes: str | None = None
    shares: Shares = field(default_factory=dict)
    day_given: bool = True
    duplicate: str | None = None


@dataclass
class AddressBook:
    me: Person
    currency: str | None
    friends: list[Person]
    groups: list[dict[str, Any]]
    categories: list[dict[str, Any]]
    initials: dict[str, dict[str, Any]]

    def label(self, person: Person) -> str:
        return "You" if person.id == self.me.id else person.name

    def group_name(self, group_id: Any) -> str:
        names = (clean(g["name"]) for g in self.groups if group_id and g["id"] == group_id)
        return next(names, "")

    def members(self, group_id: Any) -> list[Person]:
        """Who can be named: the group's members, or friends outside a group."""
        for group in self.groups:
            if group_id and group["id"] == group_id:
                return [Person.from_api(member) for member in group.get("members") or []]
        return self.friends

    def match(self, names: list[str], others: list[Person]) -> list[Person]:
        people = [find_person(name, self.me, others, self.initials) for name in names]
        seen: set[int] = set()
        for person in people:
            if person.id in seen:
                raise MatchError(f"{person.name} is listed twice.")
            seen.add(person.id)
        return people


def version(expense: dict[str, Any]) -> tuple[Any, ...]:
    return (
        expense.get("updated_at"),
        bool(expense.get("deleted_at")),
        str(expense["cost"]),
        clean(expense["description"]),
    )


def shares_of(expense: dict[str, Any]) -> Shares:
    found = {
        int(user["user_id"]): (Decimal(user["paid_share"]), Decimal(user["owed_share"]))
        for user in expense.get("users") or []
    }
    return {person: amounts for person, amounts in found.items() if any(amounts)}


def plan_new(expense: NewExpense, book: AddressBook) -> Plan:
    currency = (expense.currency or book.currency or "").upper()
    if not currency:
        raise SplitError("Say which currency to use. The account has no default.")
    description = _description(expense.description)
    total = to_amount(expense.cost, currency, "cost")
    group = find_group(expense.group, book.groups) if expense.group else None
    group_id = group["id"] if group else None  # Id 0 is Splitwise's "Non-group expenses".

    people, shares = _shares(
        book,
        book.members(group_id),
        total,
        currency,
        expense.split_between,
        expense.split_method,
        expense.paid_by or [Payer(person="me")],
    )
    day = expense.day or datetime.now().astimezone().date()
    fields: dict[str, Any] = {
        "cost": str(total),
        "description": description,
        "currency_code": currency,
        "date": f"{day.isoformat()}T12:00:00Z",
    }
    if group_id:
        fields["group_id"] = group_id
    extra_fields, extra_lines = _extras(expense, book)
    where = f" in {clean(group['name'])}" if group else ""
    return Plan(
        title=f"{description}: {total} {currency}{where}, {day.isoformat()}",
        lines=_share_lines(book, people, shares) + extra_lines,
        fields=fields | extra_fields | _user_fields(shares),
        shares=shares,
        day_given=expense.day is not None,
    )


def plan_change(change: Change, expense: dict[str, Any], book: AddressBook) -> Plan:
    deleted = bool(expense.get("deleted_at"))
    if change.action == "restore":
        if not deleted:
            raise SplitError("This expense is not deleted, so there is nothing to restore.")
        return plan_existing("restore", expense, book)
    if deleted:
        raise SplitError("This expense is deleted. Restore it first.")
    if change.action == "delete":
        return plan_existing("delete", expense, book)
    if expense.get("payment"):
        raise SplitError("This is a payment between people. Change it in Splitwise.")

    currency = expense["currency_code"]
    old_shares = shares_of(expense)
    in_expense = [Person.from_api(user["user"]) for user in expense.get("users") or []]
    fields: dict[str, Any] = {}
    if change.description is not None:
        fields["description"] = _description(change.description)
    if change.day is not None:
        fields["date"] = f"{change.day.isoformat()}T12:00:00Z"

    total = to_amount(expense["cost"], currency, "cost")
    if change.cost is not None:
        total = to_amount(change.cost, currency, "cost")
        fields["cost"] = str(total)
    if change.cost is not None or change.split_between or change.paid_by:
        others = [*in_expense, *book.members(expense.get("group_id"))]
        sharing, method = change.split_between, change.split_method
        if sharing is None:
            sharing, method = _same_split(old_shares, total, change.cost is not None, currency)
        _, shares = _shares(
            book,
            others,
            total,
            currency,
            sharing,
            method,
            change.paid_by or _same_payer(old_shares),
        )
        fields |= _user_fields(shares)
    extra_fields, _ = _extras(change, book)
    fields |= extra_fields
    if not fields:
        raise SplitError("Say what to change.")
    return plan_update(fields, expense, book)


def plan_update(fields: dict[str, Any], expense: dict[str, Any], book: AddressBook) -> Plan:
    """Show an update as before and after, and keep the old values so it can be undone."""
    # Splitwise's docs mark cost and description as required, so they are always sent.
    fields = {"cost": expense["cost"], "description": clean(expense["description"])} | fields
    old = _current_fields(expense)
    before = {key: value for key, value in old.items() if key in fields}
    if any(key.startswith("users__") for key in fields):
        before |= {key: value for key, value in old.items() if key.startswith("users__")}

    people = {p.id: p for p in [*book.friends, book.me]}
    for group in book.groups:
        people |= {int(m["id"]): Person.from_api(m) for m in group.get("members") or []}
    people |= {int(u["user_id"]): Person.from_api(u["user"]) for u in expense.get("users") or []}

    after = old
    if any(key.startswith("users__") for key in fields):
        after = {key: value for key, value in old.items() if not key.startswith("users__")}
    after = after | fields
    lines = []
    for label, get in _VISIBLE:
        was, now = get(old, people, book), get(after, people, book)
        if was != now:
            lines += [f"  - {label} before: {was}", f"  - {label} after: {now}"]
    if not lines:
        raise SplitError("This changes nothing.")
    return Plan(
        title=f"Change {title_of(expense, book)}",
        lines=lines,
        fields=fields,
        kind="update",
        expense_id=expense["id"],
        version=version(expense),
        before=before,
    )


def plan_existing(kind: Kind, expense: dict[str, Any], book: AddressBook) -> Plan:
    """Delete or restore an expense, showing what it contains."""
    people = [Person.from_api(user["user"]) for user in expense.get("users") or []]
    shares = shares_of(expense)
    return Plan(
        title=f"{kind.capitalize()} {title_of(expense, book)}",
        lines=_share_lines(book, [person for person in people if person.id in shares], shares),
        kind=kind,
        expense_id=expense["id"],
        version=version(expense),
    )


def title_of(expense: dict[str, Any], book: AddressBook) -> str:
    group = book.group_name(expense.get("group_id"))
    where = f" in {group}" if group else ""
    day = (expense.get("date") or "")[:10]
    return (
        f"{clean(expense['description'])}: {expense['cost']} {expense['currency_code']}"
        f"{where}, {day}"
    )


# --- Helpers -------------------------------------------------------------------------------


def _description(text: str) -> str:
    if not clean(text):
        raise SplitError("Give the expense a description.")
    return clean(text)


def _shares(
    book: AddressBook,
    others: list[Person],
    total: Decimal,
    currency: str,
    split_between: list[Share],
    method: SplitMethod,
    payers: list[Payer],
) -> tuple[list[Person], Shares]:
    owing = book.match([share.person for share in split_between], others)
    owed = split(total, method, [share.value for share in split_between], currency)
    paying = book.match([payer.person for payer in payers], others)
    if len(payers) == 1 and payers[0].amount is None:
        paid = [total]
    else:
        paid = split(total, "exact", [payer.amount for payer in payers], currency)

    people = {person.id: person for person in [*paying, *owing]}
    if len(people) == 1:
        raise SplitError("Include at least one other person, as payer or in the split.")
    paid_for = dict(zip((person.id for person in paying), paid, strict=True))
    owed_by = dict(zip((person.id for person in owing), owed, strict=True))
    zero = Decimal(0)
    return list(people.values()), {
        person: (paid_for.get(person, zero), owed_by.get(person, zero)) for person in people
    }


def _same_split(
    old: Shares, total: Decimal, new_cost: bool, currency: str
) -> tuple[list[Share], SplitMethod]:
    owed = {person: owes for person, (_, owes) in old.items() if owes}
    if not new_cost:
        return [Share(person=str(p), value=float(v)) for p, v in owed.items()], "exact"
    if max(owed.values()) - min(owed.values()) > smallest_unit(currency):
        raise SplitError("The old split was not equal. Say how to split the new cost.")
    return [Share(person=str(person)) for person in owed], "equal"


def _same_payer(old: Shares) -> list[Payer]:
    paid = [person for person, (amount, _) in old.items() if amount]
    if len(paid) != 1:
        raise SplitError("More than one person paid this. Say who paid what after the change.")
    return [Payer(person=str(paid[0]))]


def _user_fields(shares: Shares) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for index, (person, (paid, owes)) in enumerate(shares.items()):
        fields[f"users__{index}__user_id"] = person
        fields[f"users__{index}__paid_share"] = str(paid)
        fields[f"users__{index}__owed_share"] = str(owes)
    return fields


def _share_lines(book: AddressBook, people: list[Person], shares: Shares) -> list[str]:
    lines = []
    for person in people:
        paid, owes = shares[person.id]
        paid_text = f"paid {paid}, " if paid else ""
        lines.append(f"  - {book.label(person)}: {paid_text}share {owes}")
    return lines


def _extras(source: Extras, book: AddressBook) -> tuple[dict[str, Any], list[str]]:
    fields: dict[str, Any] = {}
    lines = []
    if source.category:
        category = find_category(source.category, book.categories)
        fields["category_id"] = category["id"]
        lines.append(f"  - Category: {category['name']}")
    if source.repeat:
        fields["repeat_interval"] = source.repeat
        if source.repeat != "never":
            lines.append(f"  - Repeats: {source.repeat}")
    if source.note is not None:
        fields["details"] = clean(source.note)
        if fields["details"]:
            lines.append(f"  - Note, visible to everyone sharing it: {fields['details']}")
    return fields, lines


def _current_fields(expense: dict[str, Any]) -> dict[str, Any]:
    return {
        "cost": expense["cost"],
        "description": clean(expense["description"]),
        "date": expense.get("date"),
        "category_id": (expense.get("category") or {}).get("id"),
        "repeat_interval": expense.get("repeat_interval") or "never",
        "details": clean(expense.get("details")),
    } | _user_fields(shares_of(expense))


def _show_shares(fields: dict[str, Any], people: dict[int, Person], book: AddressBook) -> str:
    parts = []
    index = 0
    while (key := f"users__{index}__user_id") in fields:
        person = people.get(int(fields[key])) or Person(int(fields[key]), f"id {fields[key]}")
        paid = Decimal(fields[f"users__{index}__paid_share"])
        owes = Decimal(fields[f"users__{index}__owed_share"])
        parts.append(
            (book.label(person), f"paid {paid:.2f}, " if paid else "", f"share {owes:.2f}")
        )
        index += 1
    return "; ".join(f"{name} {paid}{owes}" for name, paid, owes in sorted(parts))


def _show_category(fields: dict[str, Any], _: Any, book: AddressBook) -> str:
    for parent in book.categories:
        for category in [parent, *(parent.get("subcategories") or [])]:
            if category["id"] == fields["category_id"]:
                return clean(category["name"])
    return "none" if fields["category_id"] is None else f"id {fields['category_id']}"


_VISIBLE = (
    ("Name", lambda fields, *_: fields["description"]),
    ("Cost", lambda fields, *_: f"{Decimal(fields['cost']):.2f}"),
    ("Date", lambda fields, *_: (fields["date"] or "")[:10]),
    ("Split", _show_shares),
    ("Category", _show_category),
    ("Repeats", lambda fields, *_: fields["repeat_interval"]),
    ("Note", lambda fields, *_: fields["details"] or "none"),
)
