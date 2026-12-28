"""Checking notes, fixing and undoing, remembered initials, and richer entries."""

import httpx
import pytest
from fastmcp.exceptions import ToolError

from .fake_splitwise import FakeSplitwise, shares
from .test_server import DINNER, PREVIEW, SAVE, approve, people, preview_and_save, run

CHANGES, UNDO, CHECK = (
    "splitwise_preview_changes",
    "splitwise_preview_undo",
    "splitwise_check_note",
)
REMEMBER = "splitwise_remember_initials"


@pytest.fixture
def path(tmp_path):
    return tmp_path / "memory.json"


def split_of(expense):
    return {
        user["user_id"]: (float(user["paid_share"]), float(user["owed_share"]))
        for user in expense["users"]
    }


def find(fake, expense_id):
    return next(expense for expense in fake.expenses if expense["id"] == expense_id)


async def change(call, *changes):
    return await call(SAVE, **approve(await call(CHANGES, changes=list(changes))))


async def undo(call):
    return await call(SAVE, **approve(await call(UNDO)))


# --- Checking a note ----------------------------------------------------------------------


def line(description, cost, names, payer="me", **extra):
    return {
        "description": description,
        "cost": cost,
        "split_between": people(*names),
        "paid_by": [{"person": payer}],
        "group": "Lisbon trip",
    } | extra


def test_a_note_is_compared_line_by_line():
    everyone = ("me", "Mia", "Tom")
    note = [
        line("Dinner", 90, everyone),
        line("Tickets for the gallery", 54, everyone),
        line("Museum tickets", 45, everyone),
        line("Groceries", 36, everyone, payer="Tom"),
        line("Taxi", 20, ("me", "Zoe")),
    ]
    result, fake, _ = run(
        lambda call: call(CHECK, lines=note, since="2026-06-01", until="2026-06-30")
    )
    rows = result["lines"]
    assert [row["status"] for row in rows] == [
        "entered",
        "entered",
        "missing",
        "different_split",
        "unclear",
    ]
    assert rows[3]["in_splitwise"]["id"] == 99
    assert fake.created == []


def test_same_figures_under_another_name_are_a_maybe():
    note = [line("Supper", 90, ("me", "Mia", "Tom"), day="2026-06-14")]
    result, *_ = run(lambda call: call(CHECK, lines=note))
    assert result["lines"][0]["status"] == "maybe_entered"
    assert any("Museum tickets" in title for title in result["in_splitwise_but_not_on_the_note"])


def test_two_equal_bills_need_two_expenses():
    note = [line("Dinner", 90, ("me", "Mia", "Tom"), day="2026-06-14")] * 2
    result, *_ = run(lambda call: call(CHECK, lines=note))
    assert [row["status"] for row in result["lines"]] == ["entered", "missing"]


def test_a_note_entered_twice_without_dates_is_flagged(path):
    undated = {key: value for key, value in DINNER.items() if key != "day"}

    async def scenario(call):
        await preview_and_save(call, undated)
        return await call(PREVIEW, expenses=[undated])

    result, *_ = run(scenario, path=path)
    assert "Already in Splitwise?" in result["summary"]


def test_the_same_dated_bill_next_month_is_not_flagged(path):
    async def scenario(call):
        await preview_and_save(call, DINNER)
        return await call(PREVIEW, expenses=[DINNER | {"day": "2026-08-01"}])

    result, *_ = run(scenario, path=path)
    assert result["possible_duplicates"] == []


# --- Fixing -------------------------------------------------------------------------------


def test_leaving_someone_out_of_a_bill_and_undoing_it(path):
    async def scenario(call):
        preview = await call(
            CHANGES, changes=[{"expense_id": 103, "split_between": people("me", "Tom")}]
        )
        await call(SAVE, **approve(preview))
        fixed = split_of(find(fake, 103))
        await undo(call)
        return preview["summary"], fixed

    fake = FakeSplitwise()
    (summary, fixed), *_ = run(scenario, fake, path=path)
    assert summary == (
        "1. Change Dinner: 90.00 EUR in Lisbon trip, 2026-06-14\n"
        "  - Split before: Mia Stone share 30.00; Tom Baker share 30.00; "
        "You paid 90.00, share 30.00\n"
        "  - Split after: Tom Baker share 45.00; You paid 90.00, share 45.00"
    )
    assert fixed == {1: (90, 45), 3: (0, 45)}
    assert split_of(find(fake, 103)) == {1: (90, 30), 2: (0, 30), 3: (0, 30)}


def test_a_new_cost_keeps_an_equal_split_and_the_payer(path):
    _, fake, _ = run(lambda call: change(call, {"expense_id": 103, "cost": 120}), path=path)
    assert split_of(find(fake, 103)) == {1: (120, 40), 2: (0, 40), 3: (0, 40)}


def test_a_new_payer_keeps_the_shares(path):
    fix = {"expense_id": 99, "paid_by": [{"person": "Mia"}]}
    _, fake, _ = run(lambda call: change(call, fix), path=path)
    assert split_of(find(fake, 99)) == {2: (36, 24), 1: (0, 12)}


@pytest.mark.parametrize(
    ("fix", "message"),
    [
        ({"expense_id": 99, "cost": 50}, "Say how to split"),
        ({"expense_id": 103}, "Say what to change"),
        ({"expense_id": 103, "description": "Dinner"}, "changes nothing"),
        ({"expense_id": 100, "cost": 5}, "is deleted"),
        ({"expense_id": 101, "cost": 5}, "payment between people"),
        ({"expense_id": 103, "action": "restore"}, "not deleted"),
        ({"expense_id": 103, "split_between": people("me", "Tom Hill")}, "No one called"),
    ],
)
def test_unclear_changes_are_refused(fix, message):
    with pytest.raises(ToolError, match=message):
        run(lambda call: call(CHANGES, changes=[fix]))


def test_a_change_is_refused_if_someone_edited_the_expense_meanwhile(path):
    fake = FakeSplitwise()

    async def scenario(call):
        preview = await call(CHANGES, changes=[{"expense_id": 103, "action": "delete"}])
        fake.touch(find(fake, 103))
        return await call(SAVE, **approve(preview))

    result, *_ = run(scenario, fake, path=path)
    assert "Someone changed this" in result["failed"]["reason"] and result["saved"] == []
    assert find(fake, 103)["deleted_at"] is None


def test_declining_a_deletion_deletes_nothing(path):
    fix = {"expense_id": 103, "action": "delete"}
    result, fake, questions = run(lambda call: change(call, fix), answer="no", path=path)
    assert "Delete Dinner" in questions[0] and result["saved"] == []
    assert find(fake, 103)["deleted_at"] is None


# --- Undoing ------------------------------------------------------------------------------


def test_a_whole_note_is_undone_even_after_a_restart(path):
    fake = FakeSplitwise()
    lunch = DINNER | {"description": "Lunch", "cost": 30}
    run(lambda call: preview_and_save(call, DINNER, lunch), fake, path=path)
    result, _, questions = run(undo, fake, answer="yes", path=path)
    assert len(questions) == 1 and len(result["saved"]) == 2
    assert all(find(fake, id)["deleted_at"] for id in (501, 502))
    with pytest.raises(ToolError, match="nothing to undo"):
        run(undo, fake, path=path)


def test_undo_steps_back_one_save_at_a_time(path):
    async def scenario(call):
        await preview_and_save(call, DINNER)
        await change(call, {"expense_id": 103, "action": "delete"})
        await undo(call)
        first = find(fake, 103)["deleted_at"], find(fake, 501)["deleted_at"]
        await undo(call)
        return first

    fake = FakeSplitwise()
    first, *_ = run(scenario, fake, path=path)
    assert first == (None, None)
    assert find(fake, 501)["deleted_at"]


def test_undo_skips_what_was_already_deleted_in_splitwise(path):
    async def scenario(call):
        await preview_and_save(call, DINNER, DINNER | {"description": "Lunch"})
        find(fake, 501)["deleted_at"] = "2026-07-03"
        return await undo(call)

    fake = FakeSplitwise()
    result, *_ = run(scenario, fake, path=path)
    assert [item["id"] for item in result["saved"]] == [502]


def test_only_what_was_saved_can_be_undone(path):
    fake = FakeSplitwise()
    fake.fail_create = [None, httpx.ReadTimeout("slow")]

    async def scenario(call):
        await preview_and_save(call, DINNER, DINNER | {"description": "Lunch"})
        return await undo(call)

    result, *_ = run(scenario, fake, path=path)
    assert [item["id"] for item in result["saved"]] == [501]


def test_a_broken_local_file_never_hides_a_successful_save(path):
    async def scenario(call):
        preview = await call(PREVIEW, expenses=[DINNER])
        path.write_text("{broken")
        return await call(SAVE, **approve(preview))

    result, fake, _ = run(scenario, path=path)
    assert len(result["saved"]) == 1 and "memory.json" in result["undo_unavailable"]
    assert len(fake.created) == 1


# --- Initials -----------------------------------------------------------------------------


def initials(**who):
    return [{"initial": key, "person": person} for key, person in who.items()]


def test_initials_are_remembered_after_a_restart(path):
    fake = FakeSplitwise()
    run(lambda call: call(REMEMBER, initials=initials(R="Riya", Y="me", I="Harsh")), path=path)
    bill = {
        "description": "Costco",
        "cost": 30,
        "split_between": people("R", "Y", "I"),
        "paid_by": [{"person": "r"}],
        "group": "Apartment 5",
    }
    run(lambda call: preview_and_save(call, bill), fake, path=path)
    assert shares(fake.created[0]) == {
        6: ("30.00", "10.00"),
        1: ("0", "10.00"),
        7: ("0", "10.00"),
    }
    user, *_ = run(lambda call: call("splitwise_current_user"), path=path)
    assert user["remembered_initials"] == {"I": "Harsh Mehta", "R": "Riya Nair", "Y": "Yuna Reed"}
    left, *_ = run(lambda call: call(REMEMBER, initials=initials(I=None, R=None)), path=path)
    assert left == {"initials": {"Y": "Yuna Reed"}}


@pytest.mark.parametrize(
    ("who", "message"),
    [
        ({"Mia": "Riya"}, "already the name of Mia Stone"),
        ({"me": "Riya"}, "cannot be used"),
        ({"T": "Tom"}, "more than one person"),
    ],
)
def test_confusing_initials_are_refused(who, message, path):
    with pytest.raises(ToolError, match=message):
        run(lambda call: call(REMEMBER, initials=initials(**who)), path=path)
    assert not path.exists()


def test_an_initial_of_someone_outside_the_group_is_refused(path):
    async def scenario(call):
        await call(REMEMBER, initials=initials(H="Harsh"))
        bill = DINNER | {"split_between": people("me", "H"), "group": "Lisbon trip"}
        await call(PREVIEW, expenses=[bill])

    with pytest.raises(ToolError, match="Harsh Mehta, who is not in this group"):
        run(scenario, path=path)


# --- Richer entries -----------------------------------------------------------------------


def test_category_repeat_and_the_original_line_are_shown_and_sent(path):
    rent = DINNER | {
        "category": "rent",
        "repeat": "monthly",
        "note": "Rent: $90\n(Y, M, T) - Y",
    }

    async def scenario(call):
        preview = await call(PREVIEW, expenses=[rent, DINNER | {"category": "Food and drink"}])
        await call(SAVE, **approve(preview))
        return preview["summary"]

    summary, fake, _ = run(scenario, path=path)
    assert "- Category: Rent\n  - Repeats: monthly\n  - Note, visible to everyone" in summary
    assert fake.created[0]["category_id"] == "3"
    assert fake.created[0]["repeat_interval"] == "monthly"
    assert fake.created[0]["details"] == "Rent: $90 (Y, M, T) - Y"
    assert fake.created[1]["category_id"] == "26"


def test_an_unknown_category_is_refused():
    with pytest.raises(ToolError, match="Did you mean Groceries"):
        run(lambda call: call(PREVIEW, expenses=[DINNER | {"category": "Grocery"}]))


@pytest.mark.parametrize(
    ("description", "group", "hinted"),
    [
        ("Rent for Flat 12", None, True),
        ("Rent for Flat 12", "Flat 12", False),
        ("Rent for Flat 123", None, False),
    ],
)
def test_a_bill_that_names_a_group_but_is_not_in_it_is_pointed_out(description, group, hinted):
    rent = DINNER | {
        "description": description,
        "group": group,
        "split_between": people("me", "Mia"),
    }
    result, *_ = run(lambda call: call(PREVIEW, expenses=[rent]))
    assert ("check_before_saving" in result) is hinted
