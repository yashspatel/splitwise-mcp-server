import asyncio
import json
import re
import tempfile
from pathlib import Path

import httpx
import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.exceptions import ToolError

from splitwise_mcp.api import SplitwiseAPI
from splitwise_mcp.approval import PreviewStore
from splitwise_mcp.plans import Plan
from splitwise_mcp.server import create_server
from splitwise_mcp.store import LocalStore

from .fake_splitwise import FakeSplitwise, shares

DINNER = {
    "description": "Dinner",
    "cost": 90,
    "split_between": [{"person": "me"}, {"person": "Mia"}, {"person": "Tom Baker"}],
    "day": "2026-07-01",
}
NO_FILE = Path(tempfile.mkdtemp()) / "memory.json"
PREVIEW, SAVE = "splitwise_preview_expenses", "splitwise_save"


def people(*names, values=None):
    return [
        {"person": name} | ({"value": values[i]} if values else {}) for i, name in enumerate(names)
    ]


def run(
    scenario, fake=None, answer=None, mode="auto", read_only=False, protocol="auto", path=NO_FILE
):
    """Run a scenario against the real server. `answer` plays the person at the keyboard."""
    fake = fake or FakeSplitwise()
    questions = []

    async def person(message, response_type, params, context):
        questions.append(message)
        if answer == "no":
            return ElicitResult(action="decline")
        return ElicitResult(action="accept", content={"save": answer == "yes"})

    async def go():
        api = SplitwiseAPI("key", transport=httpx.MockTransport(fake), retry_delay=0)
        server = create_server(api, mode, read_only, LocalStore(path))
        handler = {"elicitation_handler": person} if answer else {}
        async with Client(server, mode=protocol, **handler) as session:

            async def call(tool, **arguments):
                result = await session.call_tool(tool, arguments)
                structured = result.structured_content
                if structured is None:
                    return json.loads(result.content[0].text)
                return structured.get("result", structured)

            call.session = session
            return await scenario(call)

    return asyncio.run(go()), fake, questions


def approve(preview):
    return {"preview_id": preview["preview_id"], "summary": preview["summary"]}


async def preview_and_save(call, *expenses):
    preview = await call(PREVIEW, expenses=list(expenses or [DINNER]))
    return await call(SAVE, **approve(preview))


# --- Approval: the promise this project makes ---------------------------------------------

BOTH_PROTOCOLS = pytest.mark.parametrize("protocol", ["legacy", "2026-07-28"])


def test_a_preview_saves_nothing_and_shows_names():
    result, fake, _ = run(lambda call: call(PREVIEW, expenses=[DINNER]))
    assert fake.created == []
    assert result["summary"] == (
        "1. Dinner: 90.00 EUR, 2026-07-01\n"
        "  - You: paid 90.00, share 30.00\n"
        "  - Mia Stone: share 30.00\n"
        "  - Tom Baker: share 30.00"
    )


@BOTH_PROTOCOLS
def test_the_person_is_asked_and_yes_saves_once(protocol):
    result, fake, questions = run(preview_and_save, answer="yes", mode="ask", protocol=protocol)
    assert len(questions) == 1 and "Mia Stone: share 30.00" in questions[0]
    assert len(result["saved"]) == 1 and len(fake.created) == 1
    assert shares(fake.created[0]) == {
        1: ("90.00", "30.00"),
        2: ("0", "30.00"),
        3: ("0", "30.00"),
    }


@BOTH_PROTOCOLS
@pytest.mark.parametrize("answer", ["no", "unticked"])
def test_declining_saves_nothing_and_ends_the_preview(protocol, answer):
    async def scenario(call):
        preview = await call(PREVIEW, expenses=[DINNER])
        declined = await call(SAVE, **approve(preview))
        with pytest.raises(ToolError, match="already used, declined"):
            await call(SAVE, **approve(preview))
        return declined

    result, fake, _ = run(scenario, answer=answer, protocol=protocol)
    assert "declined" in result["reason"] and fake.created == []


def test_ask_mode_refuses_when_the_app_cannot_ask():
    with pytest.raises(ToolError, match="cannot show the user"):
        run(preview_and_save, mode="ask")


def test_auto_mode_falls_back_to_the_apps_own_prompt():
    _, fake, _ = run(preview_and_save)
    assert len(fake.created) == 1


def test_a_preview_can_be_saved_only_once_even_in_parallel():
    async def scenario(call):
        preview = await call(PREVIEW, expenses=[DINNER])
        calls = [call(SAVE, **approve(preview)) for _ in range(5)]
        return await asyncio.gather(*calls, return_exceptions=True)

    results, fake, _ = run(scenario)
    assert len(fake.created) == 1
    assert sum(isinstance(result, ToolError) for result in results) == 4


def test_the_apps_own_prompt_always_shows_the_true_details():
    async def scenario(call):
        preview = await call(PREVIEW, expenses=[DINNER])
        for summary in ("", "Dinner", preview["summary"].replace("90.00", "9.00")):
            with pytest.raises(ToolError, match="copied exactly"):
                await call(SAVE, preview_id=preview["preview_id"], summary=summary)
        return await call(SAVE, **approve(preview))

    result, fake, _ = run(scenario)
    assert len(result["saved"]) == 1 and len(fake.created) == 1


def test_two_identical_coffees_are_both_saved():
    coffee = {"description": "Coffee", "cost": 4, "split_between": people("me", "Mia")}

    async def scenario(call):
        await preview_and_save(call, coffee)
        await preview_and_save(call, coffee)

    _, fake, _ = run(scenario)
    assert len(fake.created) == 2


def test_previews_expire():
    now = [0.0]
    store = PreviewStore(ttl=10, clock=lambda: now[0])
    preview = store.add(1, [Plan("t", [])])
    now[0] = 9
    assert store.get(preview.id)
    now[0] = 11
    assert store.take(preview.id) is None


def test_read_only_hides_the_tools_that_add_expenses():
    async def scenario(call):
        return {tool.name: tool for tool in await call.session.list_tools()}

    tools, *_ = run(scenario, read_only=True)
    assert len(tools) == 6 and SAVE not in tools
    tools, *_ = run(scenario)
    assert [name for name, tool in tools.items() if not tool.annotations.read_only_hint] == [
        "splitwise_remember_initials",
        SAVE,
    ]


# --- Many expenses at once ----------------------------------------------------------------


def test_a_whole_note_needs_one_approval():
    note = [
        DINNER,
        {
            "description": "Groceries",
            "cost": 47.3,
            "split_between": people("me", "Mia", "Ana", values=[20, 15.3, 12]),
            "split_method": "exact",
            "paid_by": [{"person": "Mia"}],
            "group": "flat 12",
            "day": "2026-07-02",
        },
    ]
    result, fake, questions = run(lambda call: preview_and_save(call, *note), answer="yes")
    assert len(questions) == 1 and len(result["saved"]) == 2
    groceries = fake.created[1]
    assert groceries["group_id"] == "11" and groceries["date"] == "2026-07-02T12:00:00Z"
    assert shares(groceries) == {2: ("47.30", "15.30"), 1: ("0", "20.00"), 5: ("0", "12.00")}


def test_all_problems_in_a_note_are_reported_together():
    bad = [
        DINNER,
        DINNER | {"description": "Taxi", "split_between": people("me", "Tom")},
        DINNER | {"description": "Gift", "split_between": people("me", "Zoe")},
    ]
    with pytest.raises(ToolError) as caught:
        run(lambda call: call(PREVIEW, expenses=bad))
    message = str(caught.value)
    assert "Expense 2 (Taxi)" in message and "Expense 3 (Gift)" in message


def test_a_failure_midway_reports_what_was_saved_and_keeps_the_rest():
    fake = FakeSplitwise()
    fake.fail_create = [None, httpx.ReadTimeout("slow")]
    note = [DINNER | {"description": name} for name in ("One", "Two", "Three")]

    async def scenario(call):
        first = await preview_and_save(call, *note)
        await call(SAVE, **first["preview_of_not_attempted"])
        return first

    result, fake, _ = run(scenario, fake)
    assert [item["expense"][:3] for item in result["saved"]] == ["One"]
    assert "may or may not" in result["failed"]["reason"]
    assert [fields["description"] for fields in fake.created] == ["One", "Three"]


# --- Who and how much ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"split_between": people("me", "Tom")}, r"Tom Baker \(id 3\), Tom Hill \(id 4\)"),
        ({"split_between": people("me", "Mya")}, "Did you mean Mia Stone"),
        ({"split_between": people("me", "Mia", "mia stone")}, "listed twice"),
        ({"split_between": people("me")}, "at least one other person"),
        ({"split_between": people("me", "Tom Hill"), "group": "Lisbon trip"}, "No one called"),
        ({"group": "Lisbon"}, "Did you mean Lisbon trip|Known names"),
        ({"paid_by": [{"person": "me", "amount": 80}]}, "add up to 80.00"),
    ],
)
def test_unclear_requests_are_refused(change, message):
    with pytest.raises(ToolError, match=message):
        run(lambda call: call(PREVIEW, expenses=[DINNER | change]))


def test_names_ignore_case_and_accents_and_groups_narrow_them():
    trip = DINNER | {"split_between": people("me", "tom"), "group": "LISBON TRIP"}
    flat = DINNER | {"split_between": people("me", "ana"), "group": "Flat 12"}
    _, fake, _ = run(lambda call: preview_and_save(call, trip, flat))
    assert set(shares(fake.created[0])) == {1, 3} and set(shares(fake.created[1])) == {1, 5}


def test_a_repeat_of_a_saved_expense_is_flagged():
    repeat = DINNER | {"day": "2026-06-14"}
    result, *_ = run(lambda call: call(PREVIEW, expenses=[repeat]))
    assert len(result["possible_duplicates"]) == 1 and "Already in Splitwise?" in result["summary"]


# --- Reading ------------------------------------------------------------------------------


def test_balances_say_who_owes_whom():
    friends, *_ = run(lambda call: call("splitwise_friends"))
    assert friends[0]["balances"] == [
        {"direction": "owes_you", "amount": "48.0", "currency": "EUR"}
    ]
    assert friends[1]["balances"][0]["direction"] == "you_owe"
    assert friends[3]["balances"] == []
    assert "example.com" not in str(friends)


def test_expenses_leave_out_deleted_ones():
    result, *_ = run(lambda call: call("splitwise_expenses", group="Lisbon trip"))
    assert [item["id"] for item in result["expenses"]] == [103, 102, 101, 99]
    assert result["expenses"][3]["paid_by"] == ["Tom Baker"]


def test_summary_is_exact_and_leaves_out_payments():
    result, *_ = run(
        lambda call: call("splitwise_spending_summary", since="2026-06-12", until="2026-06-14")
    )
    assert result == {
        "currencies": {
            "EUR": {
                "expenses": 3,
                "total": "180.00",
                "your_share": "60.00",
                "your_share_by_category": {"Food": "42.00", "General": "18.00"},
            }
        },
        "complete": True,
    }


def test_a_missing_key_is_explained():
    async def go():
        async with Client(create_server(None)) as session:
            await session.call_tool("splitwise_groups", {})

    with pytest.raises(ToolError, match="Missing SPLITWISE_API_KEY"):
        asyncio.run(go())


def test_web_pages_cannot_reach_the_http_server():
    from starlette.testclient import TestClient

    app = create_server(None).http_app(host_origin_protection=True)
    with TestClient(app, base_url="http://127.0.0.1:8000") as web:
        body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        for headers in ({"Host": "evil.example"}, {"Origin": "https://evil.example"}):
            response = web.post("/mcp", json=body, headers=headers)
            assert re.match("4(03|21)", str(response.status_code)), response.status_code
