import csv, json, pathlib

from gegenprobe import router

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_rule_router_four_kinds():
    assert router.rule_router("metoprolol 100 mg") == "exact"
    assert router.rule_router("pill for high blood pressure") == "meaning"
    assert router.rule_router("allergies recorded after March 2025") == "time"
    assert router.rule_router("does the brother have diabetes") == "relation"


def test_naive_bayes_learns_a_tiny_set():
    texts = ["aspirin 75 mg", "ibuprofen 400 mg", "pill for pain", "medicine against fever", "before 2020", "after 2022", "the brother's illness", "the mother's illness"]
    labels = ["exact", "exact", "meaning", "meaning", "time", "time", "relation", "relation"]
    nb = router.NaiveBayes().fit(texts, labels)
    assert nb.predict(["warfarin 5 mg", "tablet against cough", "before 2019", "the sister's illness"]) == ["exact", "meaning", "time", "relation"]


def test_questions_file_has_every_kind_and_no_empty_text():
    rows = list(csv.DictReader(open(ROOT / "datasets/router_questions.csv")))
    assert {r["label"] for r in rows} == set(router.CLASSES)
    assert all(r["text"].strip() for r in rows)
    assert len({r["text"].lower() for r in rows}) == len(rows)


def test_train_and_select_do_not_share_passages():
    path = ROOT / "data/router_train.jsonl"
    if not path.exists():
        return
    tune = json.load(open(ROOT / "data/tune_queries.json"))
    group = lambda r: tuple(sorted(tune[r["qid"]]["relevant"]))
    read = lambda p: [json.loads(l) for l in open(ROOT / p)]
    a = {group(r) for r in read("data/router_train.jsonl") if r["qid"] is not None}
    b = {group(r) for r in read("data/router_select.jsonl") if r["qid"] is not None}
    assert not (a & b)
