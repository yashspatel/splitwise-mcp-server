"""A small async client for the parts of the Splitwise API this server uses."""

import asyncio
from typing import Any

import httpx

BASE_URL = "https://secure.splitwise.com/api/v3.0"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
PAGE_SIZE = 100


class SplitwiseError(Exception):
    """A request failed. The message is safe to show to the user."""


class UnknownOutcome(SplitwiseError):
    """A write was sent, but no answer came back. It may or may not have been saved."""


class SplitwiseAPI:
    def __init__(
        self,
        api_key: str,
        base_url: str = BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delay: float = 0.5,
    ) -> None:
        self._retry_delay = retry_delay
        self._categories: list[dict[str, Any]] | None = None
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
            transport=transport,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def current_user(self) -> dict[str, Any]:
        return (await self._get("get_current_user"))["user"]

    async def friends(self) -> list[dict[str, Any]]:
        return (await self._get("get_friends"))["friends"]

    async def groups(self) -> list[dict[str, Any]]:
        return (await self._get("get_groups"))["groups"]

    async def expenses(self, wanted: int, **filters: Any) -> tuple[list[dict[str, Any]], bool]:
        """Return up to `wanted` expenses and whether more exist. Deleted ones are skipped."""
        params = {key: value for key, value in filters.items() if value is not None}
        found: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = (await self._get("get_expenses", limit=PAGE_SIZE, offset=offset, **params))[
                "expenses"
            ]
            found += [expense for expense in page if not expense.get("deleted_at")]
            offset += len(page)
            if len(found) > wanted:
                return found[:wanted], True
            if len(page) < PAGE_SIZE:
                return found, False

    async def expense(self, expense_id: int) -> dict[str, Any]:
        return (await self._get(f"get_expense/{expense_id}"))["expense"]

    async def categories(self) -> list[dict[str, Any]]:
        if self._categories is None:  # They almost never change.
            self._categories = (await self._get("get_categories"))["categories"]
        return self._categories

    async def create_expense(self, fields: dict[str, Any]) -> dict[str, Any]:
        body = await self._write("create_expense", fields)
        if not body.get("expenses"):
            raise UnknownOutcome("Splitwise sent no confirmation. Check the recent expenses.")
        return body["expenses"][0]

    async def update_expense(self, expense_id: int, fields: dict[str, Any]) -> None:
        body = await self._write(f"update_expense/{expense_id}", fields)
        if not body.get("expenses"):
            raise UnknownOutcome("Splitwise sent no confirmation. Check the expense.")

    async def delete_expense(self, expense_id: int) -> None:
        await self._confirm(f"delete_expense/{expense_id}")

    async def restore_expense(self, expense_id: int) -> None:
        await self._confirm(f"undelete_expense/{expense_id}")

    async def _confirm(self, path: str) -> None:
        body = await self._write(path, {})
        if body.get("success") is not True:
            raise SplitwiseError("Splitwise refused this.")

    async def _write(self, path: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Send one change. Never retried, because a retry could apply it twice."""
        try:
            response = await self._http.post(f"/{path}", data=fields)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise SplitwiseError("Could not reach Splitwise. Nothing was changed.") from None
        except httpx.HTTPError:
            raise UnknownOutcome(
                "Splitwise did not answer in time, so this may or may not be done. "
                "Check the recent expenses before trying again."
            ) from None
        if response.status_code >= 500:
            raise UnknownOutcome(
                f"Splitwise had an error ({response.status_code}), so this may or may not be "
                "done. Check the recent expenses before trying again."
            )
        body = self._read(response)
        if body.get("errors"):
            raise SplitwiseError(f"Splitwise refused this: {_messages(body['errors'])}")
        return body

    async def _get(self, path: str, **params: Any) -> dict[str, Any]:
        for attempt in range(3):
            last = attempt == 2
            try:
                response = await self._http.get(f"/{path}", params=params)
            except httpx.HTTPError:
                if last:
                    raise SplitwiseError("Could not reach Splitwise. Try again soon.") from None
            else:
                if last or response.status_code not in RETRY_STATUS:
                    return self._read(response)
            await asyncio.sleep(self._retry_delay * 2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _read(response: httpx.Response) -> dict[str, Any]:
        reasons = {
            401: "Splitwise rejected the API key. Check SPLITWISE_API_KEY or create a new key.",
            403: "Splitwise does not allow this for your account.",
            404: "Splitwise could not find that.",
            429: "Splitwise is limiting requests. Wait a minute and try again.",
        }
        if response.status_code in reasons:
            raise SplitwiseError(reasons[response.status_code])
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.is_success and isinstance(body, dict):
            return body
        detail = _messages((body or {}).get("errors")) if isinstance(body, dict) else ""
        raise SplitwiseError(f"Splitwise error {response.status_code}. {detail}".strip())


def _messages(errors: Any) -> str:
    """Flatten the API's error shapes ({"base": [...]}, lists, strings) into one line."""
    if isinstance(errors, dict):
        return "; ".join(filter(None, map(_messages, errors.values())))
    if isinstance(errors, list):
        return "; ".join(filter(None, map(_messages, errors)))
    return " ".join(str(errors or "").split())
