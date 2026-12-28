"""The eval grader must fail wrong results, or a perfect score would mean nothing."""

import pytest

from evals.cases import CASES

from .fake_splitwise import FakeSplitwise, expense


def created(case):
    fake = FakeSplitwise()
    case.setup(fake)
    case.change(fake)
    for number, (cost, people) in enumerate(case.expect):
        fields = case.sends | {
            "cost": cost,
            "date": f"{(case.days or ['2026-06-01'] * 12)[number]}T12:00:00Z",
        }
        if case.group:
            fields["group_id"] = case.group
        for i, (person, (paid, owed)) in enumerate(people.items()):
            fields[f"users__{i}__user_id"] = str(person)
            fields[f"users__{i}__paid_share"] = paid
            fields[f"users__{i}__owed_share"] = owed
        fake.created.append(fields)
        deleted = "2026-12-01" if case.undone else None
        fake.expenses.append(expense(501 + number, "", cost, "2026-06-01", {}, deleted_at=deleted))
    return fake


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_grader_accepts_right_and_refuses_wrong_results(case):
    answer = " ".join(case.says)
    assert case.problems(created(case), answer) == []

    extra = created(case)
    extra.created.append({"cost": "1", "date": "2026-06-01T12:00:00Z"})
    assert case.problems(extra, answer)

    if case.says:
        assert case.problems(created(case), "")
    if case.expect:
        assert case.problems(FakeSplitwise(), answer)
        wrong = created(case)
        first = wrong.created[0]
        first["users__0__owed_share"], first["users__1__owed_share"] = "0.03", "0.04"
        assert case.problems(wrong, answer)
    if case.group:
        wrong = created(case)
        del wrong.created[0]["group_id"]
        assert case.problems(wrong, answer)
    for key in case.sends:
        wrong = created(case)
        del wrong.created[0][key]
        assert case.problems(wrong, answer)
    for index in range(len(case.expect)):
        wrong = created(case)
        saved = wrong.expenses[-1 - index]
        saved["deleted_at"] = None if saved["deleted_at"] else "2026-12-01"
        assert case.problems(wrong, answer)

    touched = created(case)
    touched.expenses[0]["cost"] = "91.00"
    assert case.problems(touched, answer)


def test_leaving_the_dinner_as_it_was_fails_the_fixing_case():
    case = next(case for case in CASES if case.name == "Fixing who shared a bill")
    assert case.problems(FakeSplitwise(), "Done, Tom Baker is out.")
