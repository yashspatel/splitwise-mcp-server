"""Keeping previews, and asking the person (not the model) before anything is saved."""

import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from fastmcp import Context
from mcp_types import ElicitRequest, ElicitRequestFormParams, InputRequiredResult

ApprovalMode = Literal["auto", "ask", "client"]
STATELESS_PROTOCOL = "2026-07-28"  # From here on, servers ask by returning and being re-called.

_FORM = {
    "type": "object",
    "properties": {"save": {"type": "boolean", "title": "Save to Splitwise", "default": True}},
    "required": ["save"],
}


@dataclass
class Plan:
    """One expense, fully worked out: what the person reads, and what Splitwise receives."""

    title: str
    lines: list[str]
    fields: dict[str, Any]
    duplicate: bool = False


@dataclass
class Preview:
    id: str
    plans: list[Plan]
    expires: float
    asked: bool = False

    @property
    def summary(self) -> str:
        rows = []
        for number, plan in enumerate(self.plans, 1):
            rows += [f"{number}. {plan.title}", *plan.lines]
            if plan.duplicate:
                rows.append("  ! The same expense is already in Splitwise for this day.")
        return "\n".join(rows)


class PreviewStore:
    """Previews live in memory, expire, and can be taken out once."""

    def __init__(self, ttl: float = 15 * 60, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl
        self._clock = clock
        self._items: dict[str, Preview] = {}

    def add(self, plans: list[Plan]) -> Preview:
        now = self._clock()
        self._items = {key: item for key, item in self._items.items() if item.expires > now}
        preview = Preview(secrets.token_hex(4), plans, now + self._ttl)
        self._items[preview.id] = preview
        return preview

    def get(self, preview_id: str) -> Preview | None:
        preview = self._items.get(preview_id)
        return preview if preview and preview.expires > self._clock() else None

    def take(self, preview_id: str) -> Preview | None:
        """Remove and return a preview, so that two calls can never both save it."""
        preview = self.get(preview_id)
        self._items.pop(preview_id, None)
        return preview


def can_ask(ctx: Context) -> bool:
    capabilities = ctx.session.client_capabilities
    return bool(capabilities and capabilities.elicitation is not None)


async def ask_person(ctx: Context, preview: Preview) -> bool | InputRequiredResult:
    """Ask through the app's own dialog. The model cannot see or answer this question.

    Newer MCP connections have no channel back to the app during a call. There, the question
    is returned as the result, and the app calls the tool again with the person's answer.
    """
    message = f"Save this to Splitwise?\n\n{preview.summary}"
    if (ctx.session.protocol_version or "") < STATELESS_PROTOCOL:
        answer: Any = await ctx.session.elicit(
            message=message, requested_schema=_FORM, related_request_id=ctx.request_id
        )
    else:
        # The key ties the answer to this preview, so it cannot approve a different one.
        answer = (ctx.input_responses or {}).get(preview.id) if preview.asked else None
        if answer is None:
            preview.asked = True
            params = ElicitRequestFormParams(message=message, requested_schema=_FORM)
            return InputRequiredResult(input_requests={preview.id: ElicitRequest(params=params)})
    return answer.action == "accept" and (answer.content or {}).get("save") is True
