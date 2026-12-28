"""Matching the names people say to Splitwise users and groups.

A name that fits two people is an error that lists both. Guessing would send the
bill to the wrong person.
"""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

ME = frozenset({"me", "myself"})


class MatchError(ValueError):
    """A name could not be matched to exactly one person or group."""


@dataclass(frozen=True)
class Person:
    id: int
    first: str
    last: str = ""

    @property
    def name(self) -> str:
        return f"{self.first} {self.last}".strip()

    @classmethod
    def from_api(cls, user: dict[str, Any]) -> "Person":
        return cls(
            int(user["id"]),
            clean(user.get("first_name")),
            clean(user.get("last_name")),
        )


def clean(text: Any) -> str:
    """Collapse whitespace, so text from Splitwise stays on one line."""
    return " ".join(str(text or "").split())


def normalize(text: str) -> str:
    """Ignore case, accents and extra spaces."""
    decomposed = unicodedata.normalize("NFKD", clean(text).casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def find_person(
    name: str,
    me: Person,
    others: Iterable[Person],
    initials: Mapping[str, Mapping[str, Any]] | None = None,
) -> Person:
    wanted = normalize(name)
    if wanted in ME:
        return me
    people = list({person.id: person for person in [me, *others]}.values())
    known = (initials or {}).get(wanted)
    if wanted == "i" and not known:
        return me

    if wanted.isdigit():
        matches = [person for person in people if person.id == int(wanted)]
    else:
        matches = [p for p in people if normalize(p.name) == wanted] or [
            p for p in people if normalize(p.first) == wanted
        ]
    if known:
        meant = [person for person in people if person.id == known["id"]]
        if not meant:
            raise MatchError(
                f"'{clean(name)}' is remembered as {known['name']}, who is not in this group."
            )
        matches = list({person.id: person for person in [*meant, *matches]}.values())
    if len(matches) == 1:
        return matches[0]
    if matches:
        options = ", ".join(f"{person.name} (id {person.id})" for person in matches)
        raise MatchError(
            f"'{clean(name)}' matches more than one person: {options}. "
            "Ask the user which one, then use the full name or the id."
        )
    raise MatchError(f"No one called '{clean(name)}' here." + _hint(name, [p.name for p in people]))


def find_group(name: str, groups: Iterable[dict[str, Any]]) -> dict[str, Any]:
    groups = list(groups)
    wanted = normalize(name)
    matches = [group for group in groups if normalize(group["name"]) == wanted]
    if not matches and wanted.isdigit():
        matches = [group for group in groups if group["id"] == int(wanted)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        ids = ", ".join(str(group["id"]) for group in matches)
        raise MatchError(f"More than one group is called '{clean(name)}'. Use an id: {ids}.")
    raise MatchError(
        f"No group called '{clean(name)}'." + _hint(name, [clean(g["name"]) for g in groups])
    )


def find_category(name: str, categories: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Find a subcategory. A parent such as 'Utilities' means its 'Other', as Splitwise asks."""
    wanted = normalize(name)
    children: list[dict[str, Any]] = []
    for parent in categories:
        inside = parent.get("subcategories") or []
        if normalize(parent["name"]) == wanted:
            other = [child for child in inside if normalize(child["name"]) == "other"]
            if other:
                return other[0] | {"name": clean(parent["name"])}
        children += inside
    matches = [child for child in children if normalize(child["name"]) == wanted]
    if len(matches) == 1:
        return matches[0]
    names = [clean(child["name"]) for child in children if normalize(child["name"]) != "other"]
    raise MatchError(f"No single category called '{clean(name)}'." + _hint(name, names))


def _hint(name: str, options: list[str]) -> str:
    known = {normalize(option): option for option in options}
    known |= {normalize(option.split(" ")[0]): option for option in options if option}
    close = get_close_matches(normalize(name), known, n=3, cutoff=0.6)
    if close:
        return " Did you mean " + " or ".join(dict.fromkeys(known[key] for key in close)) + "?"
    return " Known names: " + ", ".join(options[:20]) + "." if options else ""
