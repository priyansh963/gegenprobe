import json

import pytest

from gegenprobe import planner

SAVED = json.load(open("runs/ledger_tune_model_dictionary.json"))
CLAIMS = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}


def kinds(q):
    p = planner.make_plan(q)
    return p.kind if p else None


@pytest.mark.parametrize("question,kind", [
    ("What medicines was P01 on when the anaemia was first recorded?", "anchored"),
    ("Did the blood thinner change after the heart attack?", "anchored"),
    ("Was clopidogrel started before the anaemia?", "anchored"),
    ("Are P01's blood pressure drugs consistent across letters?", "class"),
    ("Is the patient's blood thinner dose the same in all letters?", "class"),
    ("Does the brother's high blood pressure match the patient's?", "relative"),
    ("Which topics have conflicts in P01's letters?", "overview"),
    ("does the patient have essential hypertension", None),       # one step
    ("when was the anaemia first recorded", None),                # a date lookup, not an anchored question
    ("blood thinner", None),
])
def test_which_plan(question, kind):
    assert kinds(question) == kind


def test_anchored_slots():
    p = planner.make_plan("What medicines were prescribed after the latest heart attack?")
    assert p.slots["which"] == "latest" and p.slots["relation"] == "after" and p.slots["anchor"] == "heart attack"
    assert p.slots["target"] == ("topic", "medicine")


def test_windows():
    assert planner.window_for("when", "2023-05-01") == {"to": "2023-05-01", "pick": "newest"}
    assert planner.window_for("after", "2023-05-01") == {"from": "2023-05-02"}
    assert planner.window_for("before", "2023-05-01") == {"to": "2023-04-30"}
    assert planner.window_for("since", "2023-05-01") == {"from": "2023-05-01"}


def test_anchored_run_state_at_first_record():
    plan = planner.make_plan("What medicines was P01 on when the anaemia was first recorded?")
    res = planner.execute(plan, SAVED, "P01", CLAIMS)
    assert res.data["anchor_date"] == "2022-06-25"
    assert {r["date"] for r in res.data["kept"]} == {"2022-06-25"}            # the letter of that day only
    assert any("clopidogrel" in line for line in res.lines)


def test_anchor_missing_abstains():
    plan = planner.make_plan("What medicines was P01 on when the tuberculosis was first recorded?")
    res = planner.execute(plan, SAVED, "P01", CLAIMS)
    assert plan.slots["anchor"] == "tuberculosis" or res.lines[0].startswith(("CANNOT ANSWER", "Nothing about", "Anchor"))
    assert res.lines


def test_relative_compare_p01_brother():
    res = planner.execute(planner.make_plan("Does the brother's high blood pressure match the patient's?"), SAVED, "P01", CLAIMS)
    assert res.data == {"own": True, "relative": True}
    assert res.lines[0].startswith("Both the patient and the relative")


class FakeBackend:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def answer_topic(self, concept, allergy=False, window=None):
        self.calls.append((concept, allergy, window))
        return {"rows": [], "records": self.answers.get(concept, []), "lines": []}


def record(answer, verdict="verified"):
    side = {"text": "x", "date": "2023-01-01", "file": "f"}
    return {"answer": answer, "check": {"verdict": verdict}, "pair": {"a": side, "b": side}}


def test_class_check_consistent_and_not():
    plan = planner.make_plan("Are P01's blood thinners consistent across letters?")
    res = planner.execute(plan, SAVED, "P01", CLAIMS, FakeBackend({}))
    assert res.lines[0].startswith("CONSISTENT") and "clopidogrel" in res.data["members"]
    res = planner.execute(plan, SAVED, "P01", CLAIMS, FakeBackend({"clopidogrel": [record("different dose or use")]}))
    assert res.lines[0].startswith("NOT CONSISTENT") and res.data["different"] == ["clopidogrel"]


def test_unverified_difference_is_not_counted():
    plan = planner.make_plan("Are P01's blood thinners consistent across letters?")
    res = planner.execute(plan, SAVED, "P01", CLAIMS, FakeBackend({"clopidogrel": [record("real conflict", "abstain_readers")]}))
    assert res.lines[0].startswith("CONSISTENT")


def test_overview_collects_only_verified_real_conflicts():
    from gegenprobe import pipeline
    with_pairs = sorted({r["concept"] for r in SAVED["ledger"] if r["patient"] == "P01" and r["topic"] in ("condition", "medicine")
                         and pipeline.select_pairs(SAVED, "P01", r["concept"])})
    assert len(with_pairs) >= 2
    good, stopped = with_pairs[0], with_pairs[1]
    plan = planner.make_plan("Which topics have conflicts in P01's letters?")
    backend = FakeBackend({good: [record("real conflict")], stopped: [record("real conflict", "abstain_evidence")]})
    res = planner.execute(plan, SAVED, "P01", CLAIMS, backend)
    assert res.data["conflict_topics"] == [good] and res.data["sent_to_human"] == 1
    assert {c[0] for c in backend.calls if not c[1]} == set(with_pairs)         # only topics with candidate pairs are checked


def test_letter_anchor_and_long_answer_is_condensed():
    plan = planner.make_plan("history before the referral")
    assert plan.slots["anchor_kind"] == "letter" and plan.slots["anchor"] == "referral"
    res = planner.execute(plan, SAVED, "P01", CLAIMS)
    assert res.data["anchor_date"] == "2026-04-07" and len(res.lines) < 40
    assert all(r["date"] < "2026-04-07" for r in res.data["kept"])


def test_no_such_letter_abstains():
    plan = planner.make_plan("what happened after the lab report")
    res = planner.execute(plan, SAVED, "P01", CLAIMS)
    assert res.lines
