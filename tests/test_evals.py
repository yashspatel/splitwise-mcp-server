"""The eval grader must fail wrong results, or a perfect score would mean nothing."""

import pytest

from evals.cases import CASES

from .fake_splitwise import FakeSplitwise


def created(case):
    fake = FakeSplitwise()
    for number, (cost, people) in enumerate(case.expect):
        fields = {"cost": cost, "date": f"{(case.days or ['2026-06-01'] * 12)[number]}T12:00:00Z"}
        if case.group:
            fields["group_id"] = case.group
        for i, (person, (paid, owed)) in enumerate(people.items()):
            fields[f"users__{i}__user_id"] = str(person)
            fields[f"users__{i}__paid_share"] = paid
            fields[f"users__{i}__owed_share"] = owed
        fake.created.append(fields)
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
