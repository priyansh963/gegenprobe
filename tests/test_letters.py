from collections import Counter

import pytest

from gegenprobe.letters import build_documents, write_corpus
from gegenprobe.loading import load_document


def sheet(allergic=True, number=1):
    return {
        "id": f"P{number:02}", "name": "Ann Lee", "born": "1960-01-01", "sex": "F", "split": "train",
        "conditions": [{"name": "essential hypertension", "start": "2010-01-01", "stop": ""},
                       {"name": "diabetes mellitus type 2", "start": "2015-01-01", "stop": ""}],
        "medicines": [{"name": "metformin", "dose": "500 mg", "start": "2015-01-01", "stop": ""},
                      {"name": "acetaminophen", "dose": "325 mg", "start": "2016-01-01", "stop": ""}],
        "allergies": [{"substance": "penicillin", "reaction": "rash", "since": "2000-01-01"}] if allergic else [],
        "labs": [{"name": n, "value": v, "unit": u, "date": d} for n, v, u, d in [
            ("HbA1c", "6.3", "%", "2025-11-09"), ("HbA1c", "7.0", "%", "2026-11-15"),
            ("LDL cholesterol", "116.0", "mg/dL", "2026-11-15")]],
        "family_history": [{"relative": "mother", "condition": "stroke"}],
        "denied": [{"name": "chest pain"}, {"name": "tuberculosis"}],
        "suspected": [{"name": "gout"}],
    }


def statements(documents, **match):
    return [(d, s) for d in documents for s in d["statements"]
            if all(s[k] == v for k, v in match.items())]


@pytest.mark.parametrize("number", range(1, 9))
def test_every_key_statement_can_be_read_back_from_its_file(tmp_path, number):
    documents, _ = write_corpus(sheet(number % 2 == 0, number), tmp_path)
    for document in documents:
        text = " ".join(p.text for p in load_document(tmp_path / document["file"]))
        for statement in document["statements"]:
            assert statement["text"] in text, (document["file"], statement["text"])


def test_eight_dated_documents_in_four_formats():
    documents, _ = build_documents(sheet(number=1))
    dated = [d for d in documents if d["date"]]
    assert len(dated) == 8
    assert {d["file"].rsplit(".", 1)[1] for d in documents} == {"pdf", "docx", "txt", "html"}


def test_no_allergy_denial_unless_it_is_the_planted_conflict():
    documents, plants = build_documents(sheet())
    denials = statements(documents, concept="drug allergy", status="denied")
    conflicts = [p for p in plants if p["type"] == "real conflict"]
    assert len(denials) == 1 and len(conflicts) == 1
    assert denials[0][1]["id"] in conflicts[0]["statements"]


def test_plants_point_to_two_statements_in_different_documents():
    documents, plants = build_documents(sheet(allergic=False, number=2))
    where = {s["id"]: d["file"] for d in documents for s in d["statements"]}
    kinds = Counter(p["type"] for p in plants)
    assert kinds == {"real conflict": 1, "different context": 1, "different dose or use": 1, "cannot tell": 1}
    for plant in plants:
        first, second = plant["statements"]
        assert where[first] != where[second]


def test_british_style_uses_its_own_words_and_units():
    seen = set()
    for number in range(1, 13):
        documents, _ = build_documents(sheet(number=number))
        for document in documents:
            for s in document["statements"]:
                if document["style"] == "uk" and s["concept"] == "acetaminophen":
                    assert "aracetamol" in s["text"]
                    seen.add("drug")
                if document["style"] == "uk" and s["concept"] == "LDL cholesterol":
                    assert "mmol/L" in s["text"] and "3.0" in s["text"]
                    seen.add("unit")
    assert seen == {"drug", "unit"}


def test_same_sheet_gives_the_same_documents():
    assert build_documents(sheet()) == build_documents(sheet())
