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


def test_linker_top_concepts_and_threshold():
    import numpy as np
    from gegenprobe import concepts
    names = [n for n, _ in concepts._NAMES]
    rng = np.random.default_rng(0)
    vectors = {n: rng.normal(size=16) for n in names}
    vectors["blood thinner"] = vectors[names[0]] + 0.01
    encode = lambda texts: np.stack([vectors.get(t, rng.normal(size=16)) for t in texts])
    linker = concepts.EmbeddingLinker(encode, threshold=0.9)
    best, score = linker.scores(["blood thinner"])[0]
    assert best == concepts._NAMES[0][1] and score > 0.99
    top = linker.top_concepts("blood thinner", allowed={concepts._NAMES[0][1], concepts._NAMES[1][1]}, n=2)
    assert top[0][0] == concepts._NAMES[0][1] and len(top) <= 2
    assert linker.link(["unrelated words xyz"]) == [None]
