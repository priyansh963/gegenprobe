import json

from gegenprobe import scoring
from gegenprobe.ask import Asker
from test_session import CLAIMS, SAVED, fake_nli, fake_pair, fake_read


def run(question, gold, group, router=None, **kw):
    asker = Asker(SAVED, CLAIMS, (fake_read, fake_pair, fake_nli), router=router, tau=0.75, margin=0.0,
                  encoder=lambda texts: [[1.0, 0.0]] * len(texts), **kw)
    ans = asker.ask("P01", question)
    return scoring.score({"id": "X", "patient": "P01", "group": group, "gold": gold, "question": question}, ans), ans


def multi_router(q):
    return {c: float(c == "multi") for c in ("exact", "meaning", "time", "relation", "multi")}


def test_conflict_question_finds_the_planted_pair():
    key = json.load(open("data/key/P01.json"))
    plant = next(p for p in key["plants"] if p["type"] == "real conflict")
    texts = {s["id"]: s["text"] for d in key["documents"] for s in d["statements"]}
    gold = {"label": "real conflict", "statements": plant["statements"], "texts": [texts[i] for i in plant["statements"]], "topic": "allergy"}
    r, _ = run("Is the allergy list for P01 contradicted?", gold, "conflict")
    assert r["outcome"] == "correct" and r["detail"]["match"] in ("exact", "equivalent")
    assert r["detail"]["rules"] == r["detail"]["gold"]


def test_conflict_question_with_the_wrong_label_is_wrong_or_not_found():
    gold = {"label": "different dose or use", "statements": ["P01-s012", "P01-s088"], "texts": ["Aspirin.", "No known drug allergies."], "topic": "allergy"}
    r, _ = run("Is the allergy list for P01 contradicted?", gold, "conflict")
    assert r["outcome"] in ("wrong", "abstained", "missing")


def test_absent_topic_is_correct_when_nothing_is_affirmed():
    r, _ = run("Is P01 taking a water pill?", {"absent": "water pill"}, "absent")
    assert r["outcome"] == "correct"
    r, _ = run("Is P01 taking warfarin?", {"absent": "warfarin"}, "absent")
    assert r["outcome"] == "correct"


def test_absent_topic_is_wrong_when_the_system_finds_claims():
    r, _ = run("Does the patient have essential hypertension?", {"absent": "essential hypertension"}, "absent")
    assert r["outcome"] == "wrong"


def test_multi_overview_and_class_are_scored_from_plan_data():
    r, ans = run("Which topics have conflicts in P01's letters?", {"plan": "overview", "conflict_topics": ["allergy"]}, "multi", router=multi_router)
    assert r["outcome"] in ("correct", "wrong") and r["detail"]["got"] is not None
    r, _ = run("Are P01's blood pressure medicines consistent across the letters?", {"plan": "class", "class": "blood pressure medicine",
                                                                                    "members": ["amlodipine", "metoprolol"]}, "multi", router=multi_router)
    assert r["outcome"] == "correct"


def test_multi_without_the_planner_is_not_correct():
    r, _ = run("Which topics have conflicts in P01's letters?", {"plan": "overview", "conflict_topics": ["allergy"]}, "multi",
               router=multi_router, use_planner=False)
    assert r["outcome"] != "correct"


def test_lookup_exact_yes():
    r, _ = run("Does the patient have essential hypertension?", {"type": "exact", "topic": "essential hypertension", "answer": "YES"}, "lookup")
    assert r["outcome"] == "correct"
