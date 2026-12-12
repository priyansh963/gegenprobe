"""Tune queries: questions with known correct passages, built from the answer key.

A passage is correct for a query when it contains a statement of the right kind
and concept (any status: present, denied, suspected ...). Retrieval only has to
find where something is mentioned; deciding what it says comes later.
Wording of the paraphrases is written by hand and reviewed by the project owner.
"""
import json
import random
from pathlib import Path

from gegenprobe.loading import load_document

# Everyday wording that does not appear in the letters.
LAY = {
    "acid reflux": "heartburn from stomach acid",
    "anemia": "not enough red blood cells",
    "asthma": "wheezing airway disease",
    "breast cancer": "tumour of the breast",
    "carpal tunnel syndrome": "pinched nerve at the wrist",
    "chronic intractable migraine without aura": "severe recurring headaches",
    "chronic kidney disease stage 1": "early kidney damage",
    "chronic kidney disease stage 2": "mild loss of kidney function",
    "chronic sinusitis": "long lasting sinus infection",
    "diabetes mellitus type 2": "adult onset sugar disease",
    "disorder of kidney due to diabetes mellitus": "kidney damage caused by diabetes",
    "early cataract": "clouding of the eye lens",
    "essential hypertension": "persistently raised blood pressure",
    "fibromyalgia": "widespread muscle pain",
    "gout": "painful swollen joint from uric acid",
    "heart attack": "blocked heart artery with muscle damage",
    "high blood pressure": "raised pressure in the arteries",
    "hyperglycemia": "too much sugar in the blood",
    "hyperlipidemia": "too much fat in the blood",
    "hypertriglyceridemia": "high blood fat levels",
    "hypothyroidism": "underactive thyroid gland",
    "ischemic heart disease": "narrowed arteries supplying the heart",
    "malignant neoplasm of breast": "cancer growing in the breast",
    "metabolic syndrome x": "cluster of obesity, high sugar and high pressure",
    "microalbuminuria due to type 2 diabetes mellitus": "protein leaking into urine because of diabetes",
    "neuropathy due to type 2 diabetes mellitus": "nerve damage because of diabetes",
    "osteoporosis": "weak brittle bones",
    "polyp of colon": "growth inside the bowel",
    "rheumatoid arthritis": "immune attack on the joints",
    "sleep apnea": "breathing stops during sleep",
    "stroke": "brain blood vessel blocked or burst",
    "type 2 diabetes": "adult onset sugar disease",
    "ankle swelling": "puffy feet",
    "chest pain": "tightness in the chest",
    "headache": "pain in the head",
    "nausea": "feeling sick",
    "night sweats": "waking up drenched",
    "palpitations": "racing heartbeat",
    "tuberculosis": "TB lung infection",
    "HbA1c": "average blood sugar over three months",
    "BMI": "body weight relative to height",
    "LDL cholesterol": "bad cholesterol level",
    "diastolic blood pressure": "lower blood pressure number",
    "systolic blood pressure": "upper blood pressure number",
}

# Medicine questions by purpose. One phrase can cover several medicines.
MEDICINE_PURPOSE = {
    "tablet to lower cholesterol": ["simvastatin", "rosuvastatin", "lovastatin"],
    "drug that stops blood clots forming": ["clopidogrel", "prasugrel"],
    "tablet for high blood pressure": ["amlodipine", "lisinopril", "hydrochlorothiazide", "ramipril"],
    "painkiller": ["acetaminophen", "ibuprofen"],
    "reliever for wheezing": ["albuterol"],
    "treatment for high blood sugar": ["metformin", "insulin"],
    "spray for chest pain": ["nitroglycerin"],
    "bone strengthening tablet": ["alendronic acid"],
    "steroid spray for the airways": ["fluticasone"],
    "beta blocker for the heart": ["metoprolol", "atenolol"],
}
ALLERGY_LAY = {"aspirin": "reaction to acetylsalicylic acid", "codeine": "reaction to an opioid painkiller",
               "penicillin": "reaction to a common antibiotic", "ibuprofen": "reaction to an anti-inflammatory painkiller",
               "sulfonamide antibiotics": "reaction to sulfa antibiotics"}

KIND_FRAME = {"condition": "{}", "symptom": "{}", "family": "family history of {}",
              "medicine": "{} dose", "allergy": "allergic to {}", "lab": "{} result"}
LAY_FRAME = {"condition": "{}", "symptom": "{}", "family": "a relative with {}", "lab": "{}"}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _mentions(passage: str, statement: str) -> bool:
    """True if the statement is a sentence of the passage, not the tail of a longer one."""
    start = passage.find(statement)
    while start != -1:
        if start == 0 or passage[start - 2:start] == ". ":
            return True
        start = passage.find(statement, start + 1)
    return False


def build_pool(split: str, key_dir="data/key", corpus_dir="data/corpus") -> tuple[list[dict], list[dict]]:
    """Passages of all patients in a split, and their statements (patient, kind, concept, text)."""
    passages, statements = [], []
    for path in sorted(Path(key_dir).glob("P*.json")):
        key = json.loads(path.read_text())
        if key["split"] != split:
            continue
        for document in key["documents"]:
            for part in load_document(Path(corpus_dir) / key["patient"] / document["file"]):
                passages.append({"pid": len(passages), "patient": key["patient"], "file": document["file"],
                                 "heading": part.heading, "text": part.text})
            for s in document["statements"]:
                statements.append({"patient": key["patient"], "file": document["file"], "kind": s["kind"],
                                   "concept": s["concept"], "value": s.get("value", ""),
                                   "text": _norm(s["text"])})
    return passages, statements


def _values(statement: dict) -> list[str]:
    return [v.strip() for v in statement.get("value", "").split(";") if v.strip()]


def _correct(passages, statements, kind, concepts, value=None) -> set[int]:
    wanted = {(kind, c) for c in concepts}
    texts = {(s["patient"], s["file"], s["text"]) for s in statements
             if (s["kind"], s["concept"]) in wanted and (value is None or value in _values(s))}
    return {p["pid"] for p in passages
            if any(_mentions(_norm(p["text"]), t) for (pat, f, t) in texts
                   if pat == p["patient"] and f == p["file"])}


PER_CONCEPT = 5     # value queries kept per lab test or medicine


def build_value_queries(passages: list[dict], statements: list[dict], seed: int = 11) -> list[dict]:
    """Questions that contain a number: 'HbA1c 6.3', 'amlodipine 2.5 mg'. Exact tokens matter here."""
    rng = random.Random(seed)
    found: dict[tuple[str, str], set[str]] = {}
    for s in statements:
        if s["kind"] in ("lab", "medicine"):
            found.setdefault((s["kind"], s["concept"]), set()).update(_values(s))
    queries = []
    for (kind, concept), values in sorted(found.items()):
        values = sorted(values)
        rng.shuffle(values)
        for value in values[:PER_CONCEPT]:
            relevant = _correct(passages, statements, kind, [concept], value=value)
            if relevant:
                queries.append({"kind": kind, "style": "value", "text": f"{concept} {value}",
                                "relevant": sorted(relevant)})
    return queries


def build_queries(passages: list[dict], statements: list[dict]) -> list[dict]:
    """Exact and paraphrased questions for every concept in the pool. Queries with no correct passage are dropped."""
    present = sorted({(s["kind"], s["concept"]) for s in statements})
    queries = []

    def add(kind, style, text, concepts):
        relevant = _correct(passages, statements, kind, concepts)
        if relevant:
            queries.append({"kind": kind, "style": style, "text": text, "relevant": sorted(relevant)})

    for kind, concept in present:
        if kind == "medicine":
            add(kind, "exact", KIND_FRAME[kind].format(concept), [concept])
        elif kind == "allergy":
            if concept == "drug allergy":
                continue
            add(kind, "exact", KIND_FRAME[kind].format(concept), [concept])
            if concept in ALLERGY_LAY:
                add(kind, "paraphrase", ALLERGY_LAY[concept], [concept])
        else:
            add(kind, "exact", KIND_FRAME[kind].format(concept), [concept])
            if concept in LAY:
                add(kind, "paraphrase", LAY_FRAME[kind].format(LAY[concept]), [concept])
    here = {c for k, c in present if k == "medicine"}
    for phrase, concepts in MEDICINE_PURPOSE.items():
        group = [c for c in concepts if c in here]
        if group:
            add("medicine", "paraphrase", phrase, group)
    allergies = [c for k, c in present if k == "allergy"]
    add("allergy", "exact", "drug allergies", allergies)
    add("allergy", "paraphrase", "does the patient react badly to any medicine", allergies)
    return queries + build_value_queries(passages, statements)
