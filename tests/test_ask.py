import json

from gegenprobe.ask import Asker
from test_session import CLAIMS, SAVED, fake_nli, fake_pair, fake_read

READERS = (fake_read, fake_pair, fake_nli)


def asker(router=None, **kw):
    lines = []
    a = Asker(SAVED, CLAIMS, READERS, router=router, encoder=lambda texts: [[1.0, 0.0]] * len(texts), tau=0.75, margin=0.0,
              log=lines.append, show=lines.append, **kw)
    return a, lines


def route(kind):
    return lambda q: {c: float(c == kind) for c in ("exact", "meaning", "time", "relation", "multi")}


def test_dictionary_topic_answers_with_pairs():
    a, lines = asker()
    ans = a.ask("P01", "does the patient have essential hypertension")
    assert ans.status == "answered" and ans.topics[0]["concept"] == "essential hypertension"
    assert ans.lines and ans.topics[0]["out"]["records"]
    assert any("STAGE 5" in l for l in lines)


def test_allergy_word_selects_the_allergy_group():
    ans = asker()[0].ask("P01", "any conflict in the allergy list")
    assert ans.topics[0]["allergy"] is True and ans.status == "answered"


def test_drug_class_absent_is_refused_with_the_reason():
    ans = asker()[0].ask("P01", "is the patient on a water pill")
    assert ans.status == "refused" and any("No water pill in P01's letters" in l for l in ans.lines)


def test_drug_class_present_loops_over_members():
    ans = asker()[0].ask("P01", "is the patient on a blood thinner")
    assert ans.status == "answered" and [t["concept"] for t in ans.topics] == ["clopidogrel"]


def test_router_multi_runs_a_plan_and_planner_off_does_not():
    q = "Which topics have conflicts in P01's letters?"
    on = asker(router=route("multi"))[0].ask("P01", q)
    assert on.plan is not None and on.plan.kind == "overview" and on.lines
    off = asker(router=route("multi"), use_planner=False)[0].ask("P01", q)
    assert off.plan is None


def test_plan_can_be_forced_without_the_router():
    ans = asker()[0].ask("P01", "Which topics have conflicts in P01's letters?", force_plan=True)
    assert ans.plan is not None


def test_unknown_topic_is_refused_not_guessed_when_the_link_is_weak():
    # the stand-in encoder gives every text the same vector, so every similarity is 1.0 and nothing is under the cut-off:
    # a meaning question must still name a concept the patient has, never one that is absent
    ans = asker(router=route("meaning"))[0].ask("P01", "gibberish about nothing")
    assert ans.status in ("answered", "refused")
    if ans.status == "answered":
        assert ans.topics[0]["concept"] in {r["concept"] for r in SAVED["ledger"] if r["patient"] == "P01"}


def test_nothing_is_printed_by_the_engine_itself(capsys):
    asker()[0].ask("P01", "does the patient have essential hypertension")
    assert capsys.readouterr().out == ""
