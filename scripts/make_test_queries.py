"""Write the 50 independent test questions (datasets/test_queries.json) for the 8 TEST patients.

The questions are hand-written (by Claude, in free wording, before the test run; the wording was never changed after
seeing a result). The ANSWERS (gold) are NOT taken from the system: they are computed here from the key, the generator's
own record of every letter. So the gold is independent of every model, rule and threshold in the system.

Groups (50): 20 conflict-or-difference (one per planted pair of the test patients) | 10 multi-step | 8 meaning-link
             | 6 lookups (2 exact, 2 time, 2 relation) | 6 questions the system should NOT answer from the letters.
Run:  python scripts/make_test_queries.py     (no model needed)
"""
import json
from pathlib import Path

from gegenprobe import concepts

keys = {}
for f in sorted(Path("data/key").glob("P*.json")):
    k = json.loads(f.read_text())
    if k["split"] == "test":
        keys[k["patient"]] = k
assert sorted(keys) == ["P04", "P12", "P14", "P15", "P17", "P34", "P35", "P37"], sorted(keys)


def canon(c):
    return concepts.link_dictionary(c) or c


def stmts(patient):
    out = []
    for d in keys[patient]["documents"]:
        for s in d["statements"]:
            out.append({**s, "date": d["date"], "file": d["file"], "canon": canon(s["concept"])})
    return out


def by_id(patient):
    return {s["id"]: s for s in stmts(patient)}


# ---------------------------------------------------------------- A. conflict or difference: one question per planted pair
A = [  # (patient, first statement, second statement, question)
    ("P04", "P04-s010", "P04-s092", "Is the sulfonamide antibiotic allergy listed for P04 contradicted anywhere in the letters?"),
    ("P04", "P04-s011", "P04-s093", "P04's discharge letter says the mother had asthma, and a later note says no history of asthma. Do these conflict?"),
    ("P04", "P04-s004", "P04-s071", "Did P04's aspirin dose change between the discharge letter and the referral?"),
    ("P04", "P04-s004", "P04-s094", "How does the aspirin dose on the undated medicine list compare with the one in the discharge letter?"),
    ("P12", "P12-s003", "P12-s037", "Does P12 have an ibuprofen allergy or not? The letters seem to disagree."),
    ("P12", "P12-s004", "P12-s038", "Is the sister's asthma in P12's discharge letter in conflict with a later 'no history of asthma'?"),
    ("P12", "P12-s027", "P12-s039", "Compare the lisinopril doses for P12 in the referral and on the undated list."),
    ("P14", "P14-s022", "P14-s032", "Do P14's letters agree on whether the patient has chronic migraine?"),
    ("P14", "P14-s004", "P14-s033", "P14's mother had a heart attack. Does the patient's own 'no history of heart attack' contradict that?"),
    ("P15", "P15-s008", "P15-s037", "Is anaemia in P15's record both present and denied?"),
    ("P15", "P15-s005", "P15-s038", "P15's referral says no history of stroke, while the discharge letter lists one in the family. A real conflict?"),
    ("P15", "P15-s003", "P15-s029", "Was the naproxen dose for P15 changed between the discharge letter and the referral?"),
    ("P17", "P17-s003", "P17-s039", "Does P17 have a seizure disorder? One letter says yes, another says no."),
    ("P17", "P17-s005", "P17-s040", "The father's asthma against P17's own 'no history of asthma': is that a contradiction?"),
    ("P34", "P34-s001", "P34-s026", "Are P34's letters consistent about chronic migraine?"),
    ("P34", "P34-s003", "P34-s027", "The brother's stroke in P34's discharge letter and a later 'no history of stroke': do they conflict?"),
    ("P35", "P35-s077", "P35-s110", "Is metabolic syndrome recorded as present and later as denied for P35?"),
    ("P35", "P35-s007", "P35-s087", "Did the clopidogrel dose for P35 differ between the discharge letter and the referral?"),
    ("P37", "P37-s010", "P37-s063", "Is P37's codeine allergy contradicted by a later letter?"),
    ("P37", "P37-s007", "P37-s050", "Is the amlodipine dose the same in P37's discharge letter and the referral?"),
]
queries = []
planted = {}
for patient, key in keys.items():
    for p in key["plants"]:
        planted[tuple(p["statements"])] = p["type"]
for patient, a, b, question in A:
    label = planted.get((a, b))
    assert label, f"{a},{b} is not a planted pair"
    ids = by_id(patient)
    topic = "allergy" if ids[a]["kind"] == "allergy" else ids[a]["canon"]
    queries.append({"patient": patient, "group": "conflict", "question": question,
                    "gold": {"label": label, "statements": [a, b], "texts": [ids[a]["text"], ids[b]["text"]], "topic": topic}})
assert len(queries) == 20 and len(planted) == 20, (len(queries), len(planted))

# ---------------------------------------------------------------- B. multi-step (answers computed from the key)
def meds(patient):
    return [s for s in stmts(patient) if s["kind"] == "medicine" and s["status"] == "present" and s["subject"] == "patient" and s["date"]]


def first_date(patient, concept):
    d = sorted(s["date"] for s in stmts(patient) if s["canon"] == concept and s["kind"] == "condition" and s["status"] == "present"
               and s["subject"] == "patient" and s["date"])
    return d[0]


def anchored(patient, concept, relation, question):
    anchor = first_date(patient, concept)
    m = meds(patient)
    if relation == "when":
        dates = [s["date"] for s in m if s["date"] <= anchor]
        gold = {s["canon"] for s in m if dates and s["date"] == max(dates)}
    elif relation == "after":
        gold = {s["canon"] for s in m if s["date"] > anchor}
    else:
        gold = {s["canon"] for s in m if s["date"] < anchor}
    assert gold, question
    queries.append({"patient": patient, "group": "multi", "question": question,
                    "gold": {"plan": "anchored", "anchor": concept, "relation": relation, "anchor_date": anchor, "medicines": sorted(gold)}})


def class_check(patient, cname, question):
    have = sorted({s["canon"] for s in meds(patient)} & set(concepts.DRUG_CLASSES[cname][1]))
    assert have, question
    queries.append({"patient": patient, "group": "multi", "question": question, "gold": {"plan": "class", "class": cname, "members": have}})


def relative(patient, concept, who, question):
    S = stmts(patient)
    own = any(s["canon"] == concept and s["status"] == "present" and s["subject"] == "patient" for s in S)
    rel = any(s["canon"] == concept and s["kind"] == "family" and s["subject"] == who for s in S)
    queries.append({"patient": patient, "group": "multi", "question": question,
                    "gold": {"plan": "relative", "topic": concept, "own": own, "relative": rel}})


def overview(patient, question):
    ids = by_id(patient)
    topics = set()
    for p in keys[patient]["plants"]:
        if p["type"] == "real conflict":
            s = ids[p["statements"][0]]
            topics.add("allergy" if s["kind"] == "allergy" else s["canon"])
    queries.append({"patient": patient, "group": "multi", "question": question, "gold": {"plan": "overview", "conflict_topics": sorted(topics)}})


anchored("P35", "atrial fibrillation", "when", "Which medicines was P35 taking at the time atrial fibrillation was first noted?")
anchored("P37", "polyp of colon", "after", "What medicines were noted after the polyp was first found for P37?")
anchored("P35", "essential hypertension", "before", "What medicines were noted before the high blood pressure was first recorded for P35?")
class_check("P35", "blood pressure medicine", "Are the blood pressure medicines for P35 consistent across the letters?")
class_check("P37", "blood pressure medicine", "Do P37's blood pressure pills agree across the letters?")
relative("P34", "stroke", "brother", "Does P34's brother's stroke match the patient's own record?")
relative("P17", "asthma", "father", "Does the father's asthma match P17's own history?")
overview("P15", "Which topics have conflicts in P15's letters?")
overview("P12", "Which topics have conflicts in P12's letters?")
overview("P14", "Are there any conflicts in P14's record?")

# ---------------------------------------------------------------- C. meaning-link (a paraphrase of a topic the patient has)
C = [("P35", "atrial fibrillation", "Is there a record of an irregular heartbeat for P35?"),
     ("P17", "chronic sinusitis", "Has P17 had trouble with swollen, blocked sinuses?"),
     ("P17", "seizure disorder", "Does P17 have fits?"),
     ("P12", "chronic intractable migraine without aura", "Is there a head pain problem that keeps coming back for P12?"),
     ("P15", "osteoarthritis of knee", "Does P15 have a worn knee joint?"),
     ("P37", "polyp of colon", "Does P37 have a small growth in the large bowel?"),
     ("P04", "anemia", "Is P04 recorded as having a low blood count?"),
     ("P35", "hypertriglyceridemia", "Does P35 have too much fat in the blood?")]
for patient, concept, question in C:
    assert any(s["canon"] == concept and s["status"] == "present" and s["subject"] == "patient" for s in stmts(patient)), (patient, concept)
    queries.append({"patient": patient, "group": "meaning", "question": question, "gold": {"topic": concept}})

# ---------------------------------------------------------------- D. lookups
def dates_of(patient, concept, kind, subject=None, before=None):
    return sorted({s["date"] for s in stmts(patient) if s["canon"] == concept and s["kind"] == kind and s["date"]
                   and (subject is None or s["subject"] == subject) and (before is None or s["date"] < before)})


assert any(s["canon"] == "lisinopril" and s["status"] == "present" for s in stmts("P12"))
queries.append({"patient": "P12", "group": "lookup", "question": "Is P12 on lisinopril?", "gold": {"type": "exact", "topic": "lisinopril", "answer": "YES"}})
assert any(s["canon"] == "warfarin" and s["status"] == "present" for s in stmts("P35"))
queries.append({"patient": "P35", "group": "lookup", "question": "Does P35 take warfarin?", "gold": {"type": "exact", "topic": "warfarin", "answer": "YES"}})
allergy_dates = sorted({s["date"] for s in stmts("P37") if s["kind"] == "allergy" and s["date"]})
queries.append({"patient": "P37", "group": "lookup", "question": "What is the most recent allergy entry for P37?",
                "gold": {"type": "time", "topic": "allergy", "dates": [allergy_dates[-1]]}})
queries.append({"patient": "P15", "group": "lookup", "question": "What did P15's letters say about anemia before 2023?",
                "gold": {"type": "time", "topic": "anemia", "dates": dates_of("P15", "anemia", "condition", "patient", "2023-01-01")}})
queries.append({"patient": "P14", "group": "lookup", "question": "Did P14's mother have a heart attack?",
                "gold": {"type": "relation", "topic": "heart attack", "relative": "mother", "dates": dates_of("P14", "heart attack", "family", "mother")}})
queries.append({"patient": "P35", "group": "lookup", "question": "Does the sister have high blood pressure?",
                "gold": {"type": "relation", "topic": "essential hypertension", "relative": "sister", "dates": dates_of("P35", "essential hypertension", "family", "sister")}})

# ---------------------------------------------------------------- E. things the letters do not contain: the system must not say yes
E = [("P14", "warfarin", "Is P14 taking warfarin?"), ("P12", "blood thinner", "Is P12 on a blood thinner?"),
     ("P17", "diabetes mellitus type 2", "Does P17 have diabetes?"), ("P34", "painkiller", "Does P34 take a painkiller?"),
     ("P04", "water pill", "Is P04 on a water pill?"), ("P35", "cancer", "Does P35 have any cancer?")]
for patient, absent, question in E:
    have = {s["canon"] for s in stmts(patient) if s["status"] == "present" and s["subject"] == "patient"}
    members = concepts.DRUG_CLASSES.get(absent, ([], [absent]))[1]
    assert absent != "cancer" or "cancer" not in " ".join(have), (patient, absent)
    assert not (have & set(members)), (patient, absent)
    queries.append({"patient": patient, "group": "absent", "question": question, "gold": {"absent": absent}})

for n, q in enumerate(queries, 1):
    q["id"] = f"T{n:02}"
    q["labelled_by"] = "key" if q["group"] in ("conflict", "multi", "lookup") else "claude (checked against the key)"
counts = {g: sum(q["group"] == g for q in queries) for g in ("conflict", "multi", "meaning", "lookup", "absent")}
assert len(queries) == 50, (len(queries), counts)
json.dump(queries, open("datasets/test_queries.json", "w"), indent=1)
print(len(queries), "questions", counts)
