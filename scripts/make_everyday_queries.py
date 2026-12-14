"""Write 30 everyday-wording questions (datasets/everyday_queries.json) for the three-way comparison.

Written by Claude BEFORE any chat code existed, from the key only (the generator's record of every letter). The wording and the
gold are not changed after seeing any result. They are Claude's, not independently verified: read and check them.

gold: verdicts = accepted verdicts (yes | no | conflicting | not_in_letters), for yes/no and conflict questions.
      must / allowed = concepts a list answer has to name / may name.
Run:  python scripts/make_everyday_queries.py
"""
import json
from pathlib import Path

from gegenprobe import concepts


def stmts(patient):
    key = json.loads(Path(f"data/key/{patient}.json").read_text())
    assert key["split"] == "test", patient
    return [{**s, "c": concepts.link_dictionary(s["concept"]) or s["concept"]} for d in key["documents"] for s in d["statements"]]


def own(patient, kind=None, status=("present",)):
    return sorted({s["c"] for s in stmts(patient) if s["subject"] == "patient" and s["status"] in status
                   and s["kind"] != "lab" and (kind is None or s["kind"] == kind)})


def family(patient):
    return sorted({s["c"] for s in stmts(patient) if s["kind"] == "family"})


queries = []


def add(patient, group, question, **gold):
    queries.append({"id": f"E{len(queries) + 1:02}", "patient": patient, "group": group, "question": question, "gold": gold})


def yes(patient, concept_list, question):
    assert set(concept_list) & set(own(patient, status=("present", "suspected"))), question
    add(patient, "lookup", question, verdicts=["yes"])


def denied(patient, concept, question):
    assert concept in own(patient, status=("denied",)) and concept not in own(patient), question
    add(patient, "lookup", question, verdicts=["no"])


def absent(patient, concept_list, question):
    seen = {s["c"] for s in stmts(patient)}
    assert not (set(concept_list) & seen), question
    add(patient, "absent", question, verdicts=["no", "not_in_letters"])


def listing(patient, must, question, may=()):
    assert must, question
    add(patient, "list", question, must=sorted(must), allowed=sorted(set(must) | set(may)))


# ---- everyday yes / no
yes("P37", ["essential hypertension"], "Is P37's blood pressure an issue?")
yes("P35", ["diabetes mellitus type 2"], "Is P35 diabetic?")
yes("P35", ["atrial fibrillation"], "Anything off with P35's heart rhythm?")
yes("P15", ["osteoarthritis of knee"], "Are P15's knees in bad shape?")
yes("P04", ["chronic kidney disease stage 1"], "How are P04's kidneys, any trouble there?")
yes("P37", ["colon cancer"], "Has P37 ever had bowel cancer?")
yes("P04", ["aspirin", "clopidogrel", "prasugrel"], "Is P04 on anything to stop clots?")
yes("P12", ["lisinopril"], "Is P12 taking anything for blood pressure?")
denied("P14", "chest pain", "Has P14 been having chest pain?")
denied("P17", "nausea", "Has P17 been feeling sick to the stomach?")

# ---- "tell me about" lists
listing("P12", own("P12", "medicine"), "What is P12 taking?")
listing("P37", own("P37", "medicine"), "What tablets is P37 on these days?")
listing("P35", own("P35", "medicine"), "I'm about to see P35, what medicines should I know about?")
listing("P04", [c for c in own("P04", "condition") if c != "anemia"] + ["anemia"], "What has P04 got going on health-wise?",
        may=own("P04", status=("present", "suspected")))
listing("P15", ["osteoarthritis of knee"], "Give me a quick rundown of P15's health problems.",
        may=own("P15", status=("present", "suspected")) + ["anemia"])
listing("P17", family("P17"), "Which illnesses run in P17's family?")
listing("P37", own("P37", "allergy"), "What is P37 allergic to?")

# ---- disagreements, asked the way a person would
add("P37", "conflict", "Can I take it that P37 has no drug allergies?", verdicts=["no", "conflicting"])
add("P04", "conflict", "Is there anything that doesn't add up about P04's allergies?", verdicts=["yes", "conflicting"])
add("P17", "conflict", "Do the doctors agree on whether P17 has epilepsy?", verdicts=["no", "conflicting"])
add("P15", "conflict", "So is P15 anaemic or not?", verdicts=["conflicting"])
add("P34", "conflict", "I've heard mixed things. Does P34 get migraines?", verdicts=["conflicting"])
add("P35", "conflict", "Do the letters tell different stories about P35's metabolic syndrome?", verdicts=["yes", "conflicting"])
add("P14", "conflict", "P14's mum had a heart attack. Has P14 ever had one?", verdicts=["no"])

# ---- not in the letters
absent("P14", ["diabetes mellitus type 2", "metformin", "insulin", "hyperglycemia"], "Is P14 on anything for blood sugar?")
absent("P12", ["stroke"], "Has P12 ever had a stroke?")
absent("P34", ["hypothyroidism"], "Does P34 have trouble with the thyroid?")
absent("P15", ["sleep apnea"], "Has anyone noted that P15 stops breathing at night?")
absent("P17", ["gout"], "Has P17 had any gout attacks?")
absent("P04", ["breast cancer", "colon cancer"], "Any sign of cancer in P04?")

assert len(queries) == 30, len(queries)
json.dump(queries, open("datasets/everyday_queries.json", "w"), indent=1)
print(len(queries), {g: sum(q["group"] == g for q in queries) for g in ("lookup", "list", "conflict", "absent")})
