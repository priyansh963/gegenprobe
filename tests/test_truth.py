from collections import Counter

import pytest

from gegenprobe.truth import build_sheets, shorten_medicine


@pytest.mark.parametrize(
    "description, expected",
    [
        ("24 HR Metformin hydrochloride 500 MG Extended Release Oral Tablet", ("metformin", "500 mg")),
        ("amLODIPine 2.5 MG Oral Tablet", ("amlodipine", "2.5 mg")),
        ("Levothyroxine Sodium 0.075 MG Oral Tablet", ("levothyroxine", "75 mcg")),
        ("albuterol 5 MG/ML Inhalation Solution", ("albuterol", "")),
        ("Acetaminophen 300 MG / Codeine Phosphate 15 MG Oral Tablet", None),
        ("buprenorphine 2 MG / naloxone 0.5 MG Sublingual Tablet", None),
    ],
)
def test_medicine_names_are_shortened_or_dropped(description, expected):
    assert shorten_medicine(description) == expected


def tables(n=40):
    people = [
        {"Id": f"id{i:02}", "FIRST": f"Ann{i}", "LAST": "Lee22", "BIRTHDATE": "1960-01-01",
         "GENDER": "F", "DEATHDATE": ""}
        for i in range(n)
    ]
    people.append({**people[0], "Id": "dead", "DEATHDATE": "2020-01-01"})

    def condition(pid, text):
        return {"PATIENT": pid, "DESCRIPTION": text, "START": "2019-01-01", "STOP": ""}

    return {
        "patients": people,
        "conditions": [
            condition("id00", "Essential hypertension (disorder)"),
            condition("id00", "Ischemic heart disease (disorder)"),
            condition("id00", "Full-time employment (finding)"),
            condition("id00", "Overdose (disorder)"),
        ],
        # Everyone takes penicillin, so no penicillin allergy may be added.
        "medications": [
            {"PATIENT": p["Id"], "DESCRIPTION": "Penicillin V Potassium 500 MG Oral Tablet",
             "START": "2020-01-01", "STOP": "2020-01-10"}
            for p in people
        ],
        "allergies": [],
        "observations": [],
    }


def test_only_living_patients_and_wanted_conditions():
    sheets = build_sheets(tables())
    assert len(sheets) == 40
    first = sheets[0]
    assert first["name"] == "Ann Lee"
    assert [c["name"] for c in first["conditions"]] == ["essential hypertension", "ischemic heart disease"]


def test_added_facts_are_counted_marked_and_do_not_clash():
    sheets = build_sheets(tables())
    allergic = [s for s in sheets if s["allergies"]]
    assert len(allergic) == 12
    assert all(a["from"] == "added" and a["substance"] != "penicillin"
               for s in allergic for a in s["allergies"])
    for s in sheets:
        assert len(s["family_history"]) in (1, 2)
        assert len(s["denied"]) == 2
        assert len(s["suspected"]) == 1
        assert all(f["from"] == "added" for f in s["family_history"] + s["denied"] + s["suspected"])
    assert "chest pain" not in [d["name"] for d in sheets[0]["denied"]]  # has heart disease


def test_split_is_24_8_8_with_allergy_cases_in_every_group():
    sheets = build_sheets(tables())
    assert Counter(s["split"] for s in sheets) == {"train": 24, "tune": 8, "test": 8}
    assert Counter(s["split"] for s in sheets if s["allergies"]) == {"train": 7, "tune": 2, "test": 3}


def test_same_seed_gives_the_same_sheets():
    assert build_sheets(tables()) == build_sheets(tables())
