import csv, json, pathlib, re
from gegenprobe import pair_phrasing, phrasing, reasons

ROOT = pathlib.Path(__file__).resolve().parents[1]
dated = lambda s, subj="patient", v="": {"status": s, "subject": subj, "value": v, "date": "2025-01-01"}


def test_policy_five_answers():
    assert reasons.policy(dated("present"), dated("denied")) == "real conflict"
    assert reasons.policy(dated("present"), dated("denied", "relative")) == "different context"
    assert reasons.policy(dated("present", v="10 mg"), dated("present", v="20 mg")) == "different dose or use"
    assert reasons.policy(dated("present"), {**dated("denied"), "date": None}) == "cannot tell"
    assert reasons.policy(dated("denied"), dated("denied")) == "no real difference"


def test_undated_comes_before_everything_else():
    assert reasons.policy({**dated("present"), "date": ""}, dated("present", "relative")) == "cannot tell"


def test_suspected_is_never_a_conflict():
    assert reasons.policy(dated("suspected"), dated("denied")) == "cannot tell"


def test_nli_plain_reading():
    assert reasons.nli_to_class({"contradiction": .7, "entailment": .2, "neutral": .1}) == "real conflict"
    assert reasons.nli_to_class({"contradiction": .1, "entailment": .8, "neutral": .1}) == "no real difference"


def test_pair_input_shows_date_and_origin():
    claim = {"text": "Gout.", "date": "2025-01-02", "origin": "member"}
    assert reasons.claim_text(claim) == "Gout. [2025-01-02, member]"
    assert reasons.claim_text({"text": "Gout.", "date": None, "origin": None}) == "Gout. [no date, unknown]"


def test_predict_rules_uses_reader_fields_and_dose():
    pairs = [{"a": {"text": "Simvastatin 10 mg.", "date": "2024-01-01"}, "b": {"text": "Simvastatin 20 mg.", "date": "2025-01-01"}}]
    read = lambda items: [("present", "patient")] * len(items)
    assert reasons.predict_rules(pairs, read) == ["different dose or use"]


def test_training_pairs_are_labelled_by_the_policy_and_cover_five_answers():
    train, held = pair_phrasing.build(per_kind=12)
    assert {p["label"] for p in train} == set(reasons.CLASSES)
    for p in train + held:
        assert reasons.policy({**p["a"]}, {**p["b"]}) == p["label"]
    assert not {f for p in train for f in p["frames"]} & {f for p in held for f in p["frames"]}


def _norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def test_hard_pairs_share_no_sentence_with_the_wording_templates():
    seen = set()
    for frame, *_ in phrasing.PATIENT + phrasing.ABBREV:
        for c in phrasing.CONCEPTS + phrasing.ABBREV_CONCEPTS:
            seen.add(_norm(frame.format(c=c)))
    for frame, *_ in phrasing.RELATIVE:
        for c in phrasing.CONCEPTS:
            for r in phrasing.RELATIVES:
                seen.add(_norm(frame.format(c=c, r=r)))
    for row in csv.DictReader(open(ROOT / "datasets/hard_pairs.csv")):
        for key in ("text_a", "text_b"):
            assert _norm(row[key]) not in seen, row[key]


def test_hard_pairs_labels_follow_the_policy_on_their_own_fields():
    rows = list(csv.DictReader(open(ROOT / "datasets/hard_pairs.csv")))
    assert len(rows) == 60 and {r["label"] for r in rows} == set(reasons.CLASSES)
    undated = [r for r in rows if not r["date_b"]]
    assert all(r["label"] == "cannot tell" for r in undated) and len(undated) == 12


def test_nli_text_keeps_the_line_above_and_heading():
    claim = {"text": "Stroke.", "heading": "On review", "lead": "Ruled out:"}
    assert reasons.nli_text(claim) == "[On review] Ruled out: Stroke."
    assert reasons.nli_text(claim, context=False) == "Stroke."
    assert reasons.nli_text({"text": "Stroke."}) == "Stroke."
