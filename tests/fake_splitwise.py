"""A stand-in for Splitwise with invented people. Used by the tests and the evals."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpx


def user(id: int, first: str, last: str) -> dict[str, Any]:
    return {"id": id, "first_name": first, "last_name": last, "email": f"u{id}@example.com"}


ME = user(1, "Yuna", "Reed") | {"default_currency": "EUR"}
MIA, TOM_B, TOM_H, ANA = (
    user(2, "Mia", "Stone"),
    user(3, "Tom", "Baker"),
    user(4, "Tom", "Hill"),
    user(5, "Ána", "Silva"),
)
RIYA, HARSH, SARA = user(6, "Riya", "Nair"), user(7, "Harsh", "Mehta"), user(8, "Sara", "Lopez")
USERS = {p["id"]: p for p in (ME, MIA, TOM_B, TOM_H, ANA, RIYA, HARSH, SARA)}


def expense(id: int, description: str, cost: str, day: str, shares: dict, **extra: Any) -> dict:
    """shares maps a user id to (paid, owed)."""
    return {
        "id": id,
        "description": description,
        "cost": cost,
        "currency_code": "EUR",
        "date": f"{day}T12:00:00Z",
        "deleted_at": None,
        "payment": False,
        "group_id": 10,
        "category": {"id": 1, "name": "General"},
        "users": [
            {"user_id": id, "user": USERS[id], "paid_share": paid, "owed_share": owed}
            for id, (paid, owed) in shares.items()
        ],
    } | extra


CATEGORIES = [
    {
        "id": 25,
        "name": "Food and drink",
        "subcategories": [
            {"id": 12, "name": "Groceries"},
            {"id": 13, "name": "Dining out"},
            {"id": 26, "name": "Other"},
        ],
    },
    {
        "id": 27,
        "name": "Home",
        "subcategories": [{"id": 3, "name": "Rent"}, {"id": 28, "name": "Other"}],
    },
]


class FakeSplitwise:
    def __init__(self) -> None:
        self.created: list[dict[str, str]] = []
        self.edits = 0
        self.requests: list[httpx.Request] = []
        self.fail: list[Any] = []  # Responses or exceptions to use up first.
        self.fail_create: list[Any] = []
        self.friends = [
            MIA | {"balance": [{"amount": "48.0", "currency_code": "EUR"}]},
            TOM_B | {"balance": [{"amount": "-12.5", "currency_code": "EUR"}]},
            TOM_H | {"balance": []},
            ANA | {"balance": [{"amount": "0.0", "currency_code": "EUR"}]},
            *(person | {"balance": []} for person in (RIYA, HARSH, SARA)),
        ]
        self.groups = [
            {"id": 0, "name": "Non-group expenses", "members": [ME]},
            {"id": 10, "name": "Lisbon trip", "members": [ME, MIA, TOM_B]},
            {"id": 11, "name": "Flat 12", "members": [ME, MIA, ANA]},
            {"id": 12, "name": "Apartment 5", "members": [ME, RIYA, HARSH, SARA]},
        ]
        food = {"category": {"id": 2, "name": "Food"}}
        self.expenses = [
            expense(
                103,
                "Dinner",
                "90.00",
                "2026-06-14",
                {1: ("90.00", "30.00"), 2: ("0.00", "30.00"), 3: ("0.00", "30.00")},
                **food,
            ),
            expense(
                102,
                "Museum tickets",
                "54.00",
                "2026-06-13",
                {1: ("54.00", "18.00"), 2: ("0.00", "18.00"), 3: ("0.00", "18.00")},
            ),
            expense(
                101,
                "Payment",
                "20.00",
                "2026-06-13",
                {2: ("20.00", "0.00"), 1: ("0.00", "20.00")},
                payment=True,
            ),
            expense(
                100,
                "Entered by mistake",
                "500.00",
                "2026-06-12",
                {1: ("500.00", "250.00"), 2: ("0.00", "250.00")},
                deleted_at="2026-06-12",
            ),
            expense(
                99,
                "Groceries",
                "36.00",
                "2026-06-12",
                {3: ("36.00", "0.00"), 1: ("0.00", "12.00"), 2: ("0.00", "24.00")},
                **food,
            ),
        ]

    def touch(self, item: dict[str, Any]) -> None:
        self.edits += 1
        item["updated_at"] = f"edit {self.edits}"

    def write(self, item: dict[str, Any], fields: dict[str, str]) -> None:
        """Apply form fields the way Splitwise does: given shares replace all old ones."""
        self.touch(item)
        for key in ("description", "cost", "currency_code", "date", "details", "repeat_interval"):
            if key in fields:
                item[key] = fields[key]
        if "group_id" in fields:
            item["group_id"] = int(fields["group_id"])
        if "category_id" in fields:
            item["category"] = {"id": int(fields["category_id"]), "name": "Chosen"}
        if split := shares(fields):
            item["users"] = [
                {"user_id": id, "user": USERS[id], "paid_share": paid, "owed_share": owed}
                for id, (paid, owed) in split.items()
            ]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path.split("/v3.0/")[-1].strip("/")
        failures = self.fail_create if path == "create_expense" else self.fail
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            if failure is not None:
                return failure
        return httpx.Response(200, json=self.answer(path, request.url.params, request.content))

    def answer(self, path: str, params: Any, body: bytes) -> dict[str, Any]:
        if path == "get_current_user":
            return {"user": ME}
        if path == "get_friends":
            return {"friends": self.friends}
        if path == "get_groups":
            return {"groups": self.groups}
        if path == "get_expenses":
            group, after, before = (
                params.get(key) for key in ("group_id", "dated_after", "dated_before")
            )
            matches = [
                e
                for e in self.expenses
                if (not group or e["group_id"] == int(group))
                and (not after or e["date"] >= after)
                and (not before or e["date"] <= before)
            ]
            start = int(params.get("offset", 0))
            return {"expenses": matches[start : start + int(params.get("limit", 20))]}
        if path == "create_expense":
            fields = dict(parse_qsl(body.decode()))
            self.created.append(fields)
            made = expense(500 + len(self.created), "", "0", "2026-01-01", {}, group_id=None)
            self.write(made, fields)
            self.expenses.insert(0, made)
            return {"expenses": [made], "errors": {}}
        if path == "get_categories":
            return {"categories": CATEGORIES}
        action, _, number = path.partition("/")
        found = next((e for e in self.expenses if str(e["id"]) == number), None)
        if action == "get_expense" and found:
            return {"expense": found}
        if action == "update_expense" and found:
            self.write(found, dict(parse_qsl(body.decode(), keep_blank_values=True)))
            return {"expenses": [found], "errors": {}}
        if action in ("delete_expense", "undelete_expense") and found:
            found["deleted_at"] = "2026-12-01T00:00:00Z" if action == "delete_expense" else None
            self.touch(found)
            return {"success": True, "errors": {}}
        raise AssertionError(f"Unexpected request: {path}")


def shares(fields: dict[str, str]) -> dict[int, tuple[str, str]]:
    """Read (paid, owed) per user id from a created expense."""
    count = sum(key.endswith("__user_id") for key in fields)
    return {
        int(fields[f"users__{i}__user_id"]): (
            fields[f"users__{i}__paid_share"],
            fields[f"users__{i}__owed_share"],
        )
        for i in range(count)
    }


def serve(fake: FakeSplitwise) -> ThreadingHTTPServer:
    """Serve the fake over HTTP on a free local port."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            path = url.path.strip("/")
            data = json.dumps(fake.answer(path, dict(parse_qsl(url.query)), body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_POST = do_GET

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":  # Try the server without a Splitwise account. See the README.
    running = serve(FakeSplitwise())
    print(f"SPLITWISE_BASE_URL=http://127.0.0.1:{running.server_port}", flush=True)
    print(f"Fake Splitwise from {Path(__file__).name}. Press Ctrl+C to stop.", file=sys.stderr)
    threading.Event().wait()
