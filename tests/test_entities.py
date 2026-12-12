import json, pathlib
import pytest
from gegenprobe import entities as E, ner_phrasing as NP

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_parse_markup_gives_plain_text_and_spans():
    text, spans = E.parse_markup("He takes [DRUG metformin] [DOSE 500 mg].")
    assert text == "He takes metformin 500 mg."
    assert [(text[a:b], k) for a, b, k in spans] == [("metformin", "DRUG"), ("500 mg", "DOSE")]


def test_tags_round_trip():
    text, spans = E.parse_markup("[RELATIVE Father] had [CONDITION heart attack].")
    tags = E.spans_to_tags(text, spans)
    assert tags == ["B-RELATIVE", "O", "B-CONDITION", "I-CONDITION", "O"]
    assert E.tags_to_spans(text, tags) == sorted(spans)


def test_span_off_word_border_is_refused():
    with pytest.raises(ValueError):
        E.spans_to_tags("Metformin 500 mg.", [(0, 4, "DRUG")])


def test_rules_find_drug_dose_and_relation():
    text = "Paracetamol 162.5 mg twice daily."
    spans = E.extract_rules(text)
    kinds = {(text[a:b], k) for a, b, k in spans}
    assert ("Paracetamol", "DRUG") in kinds and ("162.5 mg twice daily", "DOSE") in kinds
    assert ("has_dose", "paracetamol", "162.5 mg twice daily") in E.pair_relations(text, spans)


def test_family_relation_from_heading_context():
    text, spans = "Heart attack.", [(0, 12, "CONDITION")]
    assert ("family", "father", "heart attack") in E.pair_relations(text, spans, "Family history: Father")


def test_lab_relation_pairs_date_with_value():
    text = "Test: HbA1c (%) | 03.12.2025: 6.4"
    spans = E.extract_rules(text)
    assert ("measured", "hba1c", "03.12.2025", "6.4") in E.pair_relations(text, spans)


def test_scores_count_exact_matches_only():
    gold = [[(0, 4, "DRUG"), (5, 9, "DOSE")]]
    pred = [[(0, 4, "DRUG"), (5, 8, "DOSE")]]
    s = E.score_entities(gold, pred)
    assert s["DRUG"]["f1"] == 1.0 and s["DOSE"]["f1"] == 0.0 and s["ALL"]["recall"] == 0.5


def test_gold_spans_align_on_all_tune_sentences():
    rows = [json.loads(l) for l in open(ROOT / "data/claims_tune.jsonl")]
    for r in rows:
        E.spans_to_tags(r["text"], E.gold_entities(r))


def test_training_frames_are_valid_and_split_by_frame():
    rows = NP.build()
    assert len(rows) > 200
    for r in rows:
        E.spans_to_tags(r["text"], r["spans"])
    train, held = NP.split_by_frame(rows)
    assert not {r["frame"] for r in train} & {r["frame"] for r in held}


def test_hard_entity_file_is_valid():
    for line in open(ROOT / "datasets/hard_entities.txt"):
        text, spans = E.parse_markup(line.strip())
        E.spans_to_tags(text, spans)


def test_dose_includes_frequency_words():
    for text, dose in [("Warfarin 5 mg daily.", "5 mg daily"), ("takes 500 mg twice a day.", "500 mg twice a day"),
                       ("Lisinopril 10 mg every morning.", "10 mg every morning"), ("Insulin 10 units before meals.", "10 units")]:
        found = [text[a:b] for a, b, k in E.extract_rules(text) if k == "DOSE"]
        assert found == [dose]


def test_hybrid_takes_dose_from_rules_and_rest_from_tagger():
    text = "Warfarin 5 mg daily."
    rules = [(0, 8, "DRUG"), (9, 19, "DOSE")]
    model = [(0, 8, "DRUG"), (9, 13, "DOSE"), (14, 19, "REACTION")]
    out = E.combine(rules, model)
    assert (9, 19, "DOSE") in out and (0, 8, "DRUG") in out and (14, 19, "REACTION") not in out and (9, 13, "DOSE") not in out
