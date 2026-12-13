import json

from gegenprobe import planner, pipeline, reasons
from gegenprobe.session import Session

SAVED = json.load(open("runs/ledger_tune_model_dictionary.json"))
CLAIMS = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}
BY_TEXT = {(c["text"], c.get("heading", ""), c.get("lead", "")): c for c in CLAIMS.values()}


def fake_read(items):
    out = []
    for i in items:
        c = BY_TEXT[(i["text"], i.get("heading", ""), i.get("lead", ""))]
        out.append((c["status"], c["subject"]))
    return out


def fake_pair(pairs):
    # the stored labels, read the same way the rules reader reads them, so the verifier's second opinion agrees
    labels = []
    for p in pairs:
        f = [{"status": c["status"], "subject": c["subject"], "value": pipeline.ledger_mod.extract_value(c["text"]), "date": c.get("date")} for c in (p["a"], p["b"])]
        labels.append(reasons.policy(*f))
    return labels


def fake_nli(pairs):
    return [{"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1} for _ in pairs]


def make():
    return Session(SAVED, CLAIMS, "P01", fake_read, fake_pair, fake_nli)


def test_answer_topic_hypertension_has_pairs_and_lines():
    out = make().answer_topic("essential hypertension")
    assert out["records"] and out["lines"][0].startswith(("YES", "NO", "CONFLICT"))
    assert all(r["check"]["verdict"] for r in out["records"])


def test_window_filters_rows_and_pairs():
    full = make().answer_topic("essential hypertension")
    cut = make().answer_topic("essential hypertension", window={"to": "2023-12-31"})
    assert len(cut["rows"]) < len(full["rows"]) and len(cut["pairs"]) <= len(full["pairs"])


def test_no_models_needed_when_no_pairs():
    calls = []
    s = Session(SAVED, CLAIMS, "P01", lambda i: calls.append(i), None, None)
    out = s.answer_topic("polyp of colon")
    assert out["records"] == [] and calls == []


def test_planner_runs_on_the_session_class_check():
    plan = planner.make_plan("Are P01's blood pressure drugs consistent across letters?")
    res = planner.execute(plan, SAVED, "P01", CLAIMS, make())
    assert res.lines and "amlodipine" in res.data["members"]


def test_planner_overview_runs_on_the_session():
    res = planner.execute(planner.make_plan("Which topics have conflicts in P01's letters?"), SAVED, "P01", CLAIMS, make())
    assert "conflict_topics" in res.data
    print(res.lines)
