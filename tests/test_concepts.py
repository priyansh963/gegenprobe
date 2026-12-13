import csv

import numpy as np

from gegenprobe import concepts as c


def test_normalise_makes_uk_and_us_spelling_equal():
    assert c.normalise("Anaemia.") == c.normalise("Anemia") == "anemia"
    assert c.normalise("Low haemoglobin") == c.normalise("low hemoglobin")
    assert c.normalise("Sulphonamide antibiotics") == "sulfonamide antibiotics"
    assert c.normalise("Non-ST segment") == "non-st segment"


def test_dictionary_links_synonyms_and_cue_words_to_one_concept():
    assert c.link_dictionary("Anaemia.") == c.link_dictionary("No history of anemia.") == "anemia"
    assert c.link_dictionary("High blood pressure.") == c.link_dictionary("Hypertension.") == "essential hypertension"
    assert c.link_dictionary("Paracetamol 162.5 mg twice daily.") == "acetaminophen"
    assert c.link_dictionary("NKDA.") == "drug allergy"


def test_longest_name_wins():
    assert c.link_dictionary("Microalbuminuria due to type 2 diabetes mellitus.") == "microalbuminuria due to type 2 diabetes mellitus"
    assert c.link_dictionary("Type 2 diabetes mellitus.") == "diabetes mellitus type 2"
    assert c.link_dictionary("Test: systolic blood pressure (mmHg) | 03.12.2025: 130.0") == "systolic blood pressure"


def test_short_names_match_whole_words_only():
    assert c.link_dictionary("BMI") == "bmi"          # 'mi' must not match inside 'bmi'
    assert c.link_dictionary("Admitted to the ward.") is None


def test_unknown_thing_is_not_linked():
    assert c.link_dictionary("Hepatitis B.") is None


def test_every_name_belongs_to_exactly_one_concept():
    seen = {}
    for name, concept in c.all_names():
        assert seen.setdefault(name, concept) == concept, name


def test_mention_of_removes_cues_doses_and_value_columns():
    assert c.mention_of("Father never had high blood pressure.") == "high blood pressure"
    assert c.mention_of("Aspirin 40.5 mg twice daily.") == "Aspirin"
    assert c.mention_of("Test: HbA1c (%) | 03.12.2025: 6.4 | 23.09.2026: 6.2") == "HbA1c"
    assert c.mention_of("Penicillin (nausea).") == "Penicillin"


def _toy_encode(texts):
    """Letter counts: crude, but the same word always gets the same vector."""
    return np.array([[t.lower().count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"] for t in texts], dtype=float) + 0.01


def test_embedding_linker_finds_the_closest_concept_and_can_say_none():
    linker = c.EmbeddingLinker(_toy_encode)
    assert linker.link(["osteoporosis"]) == ["osteoporosis"]
    strict = c.EmbeddingLinker(_toy_encode, threshold=1.5)       # no cosine can reach this
    assert strict.link(["osteoporosis"]) == [None]


def test_hybrid_asks_the_dictionary_first():
    assert c.link_hybrid("Anaemia.", "gout") == "anemia"
    assert c.link_hybrid("something unknown", "gout") == "gout"
    assert c.link_hybrid("something unknown", None) is None


def test_hard_link_set_points_only_at_known_concepts():
    rows = list(csv.DictReader(open("datasets/hard_links.csv")))
    assert len(rows) >= 50 and {r["split"] for r in rows} == {"dev", "test"}
    for r in rows:
        assert r["concept"] == "none" or r["concept"] in c.CONCEPTS, r


def test_drug_class_phrases():
    assert c.link_class("is the patient on a blood thinner?")[0] == "blood thinner"
    assert c.link_class("any water tablet?")[0] == "water pill"
    assert c.link_class("is she on simvastatin") is None          # 'statin' inside a drug name is not the class word
    assert c.link_class("does he have high blood pressure") is None


def test_drug_class_members_exist():
    for name, (phrases, members) in c.DRUG_CLASSES.items():
        for member in members:
            assert member in c.CONCEPTS, (name, member)
