import asyncio

import httpx
import pytest

from splitwise_mcp.api import SplitwiseAPI, SplitwiseError, UnknownOutcome

from .fake_splitwise import FakeSplitwise, expense


def run(fake, call):
    async def go():
        api = SplitwiseAPI("secret-key", transport=httpx.MockTransport(fake), retry_delay=0)
        try:
            return await call(api)
        finally:
            await api.close()

    return asyncio.run(go())


def test_sends_the_key_to_splitwise():
    fake = FakeSplitwise()
    run(fake, lambda api: api.current_user())
    assert fake.requests[0].headers["Authorization"] == "Bearer secret-key"
    assert str(fake.requests[0].url) == "https://secure.splitwise.com/api/v3.0/get_current_user"


def test_reads_are_retried():
    fake = FakeSplitwise()
    fake.fail = [httpx.Response(503), httpx.ReadTimeout("slow")]
    assert run(fake, lambda api: api.current_user())["id"] == 1
    assert len(fake.requests) == 3


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.ConnectError("offline"), SplitwiseError),
        (httpx.ReadTimeout("slow"), UnknownOutcome),
        (httpx.Response(502), UnknownOutcome),
        (httpx.Response(200, json={"expenses": [], "errors": {"base": ["No"]}}), SplitwiseError),
    ],
)
def test_writes_are_never_retried(failure, error):
    fake = FakeSplitwise()
    fake.fail_create = [failure]
    with pytest.raises(SplitwiseError) as caught:
        run(fake, lambda api: api.create_expense({"cost": "1"}))
    assert type(caught.value) is error
    assert len(fake.requests) == 1


def test_errors_never_contain_the_key():
    fake = FakeSplitwise()
    fake.fail = [httpx.Response(401, json={"error": "Invalid API Request: secret-key"})]
    with pytest.raises(SplitwiseError, match="rejected the API key") as caught:
        run(fake, lambda api: api.current_user())
    assert "secret-key" not in str(caught.value)


def test_pages_until_enough_visible_expenses():
    fake = FakeSplitwise()
    fake.expenses = [
        expense(i, "x", "1.00", "2026-06-01", {}, deleted_at="2026-06-02" if i % 2 else None)
        for i in range(250)
    ]
    found, more = run(fake, lambda api: api.expenses(110))
    assert len(found) == 110 and more
    found, more = run(fake, lambda api: api.expenses(125))
    assert len(found) == 125 and not more
