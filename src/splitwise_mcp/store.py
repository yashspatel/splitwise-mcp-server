"""What is remembered on this computer: initials, and how to undo recent saves.

Kept in one small JSON file, separately for each Splitwise account.
"""

import json
import os
import secrets
from pathlib import Path
from typing import Any

from platformdirs import user_data_path

KEEP_SAVES = 20


class StoreError(Exception):
    """The local file could not be used. The message is safe to show to the user."""


def default_path() -> Path:
    folder = os.getenv("SPLITWISE_DATA_DIR")
    return (Path(folder) if folder else user_data_path("splitwise-mcp", False)) / "memory.json"


class LocalStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def initials(self, account: int) -> dict[str, dict[str, Any]]:
        """Map each remembered initial to {"id", "name"} of a person."""
        return self._account(self._load(), account)["initials"]

    def remember(self, account: int, initials: dict[str, dict[str, Any] | None]) -> None:
        """Add or replace initials. None forgets one."""
        data = self._load()
        known = self._account(data, account)["initials"]
        for initial, person in initials.items():
            if person is None:
                known.pop(initial, None)
            else:
                known[initial] = person
        self._write(data)

    def add_save(self, account: int, steps: list[dict[str, Any]]) -> None:
        """Record how to reverse one save. Each step gets a key, so it is undone only once."""
        data = self._load()
        saves = self._account(data, account)["saves"]
        saves.append([step | {"key": secrets.token_hex(4)} for step in steps])
        del saves[:-KEEP_SAVES]
        self._write(data)

    def last_save(self, account: int) -> list[dict[str, Any]]:
        saves = self._account(self._load(), account)["saves"]
        return saves[-1] if saves else []

    def drop_steps(self, account: int, keys: set[str]) -> None:
        data = self._load()
        mine = self._account(data, account)
        kept = ([step for step in save if step["key"] not in keys] for save in mine["saves"])
        mine["saves"] = [save for save in kept if save]
        self._write(data)

    @staticmethod
    def _account(data: dict[str, Any], account: int) -> dict[str, Any]:
        return data.setdefault(str(account), {"initials": {}, "saves": []})

    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise StoreError(
                f"Could not read {self._path}. Fix or delete that file to use initials and undo."
            ) from None

    def _write(self, data: dict[str, Any]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            draft = self._path.with_suffix(f".{os.getpid()}.tmp")
            draft.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            draft.replace(self._path)  # Never leaves a half-written file behind.
        except OSError:
            raise StoreError(f"Could not write {self._path}.") from None
