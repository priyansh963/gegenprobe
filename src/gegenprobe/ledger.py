"""The claim ledger and the candidate pairs.

The ledger is one table with a row per claim: which patient, which standard concept, present / denied / suspected,
whose condition, current or past, any dose or value, and where it was written (letter, date, official or member).
Candidate pairs are two claims about the SAME thing from DIFFERENT letters that do not say the same. Most are
harmless (a dose changed, a father's illness against the patient's own), so this step only lists them.
The next stage decides conflict or difference.
"""
import re
from itertools import combinations

DOSE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?)(?:\s+(?:once|twice|three times)\s+daily)?", re.IGNORECASE)


def topic_of(heading: str, kind: str) -> str:
    """Which kind of statement this is: allergy, medicine, lab, or condition (symptoms count as conditions).
    The heading decides, because 'Aspirin.' means an allergy under Allergies and a medicine under Medication."""
    low = heading.lower()
    if "allerg" in low:
        return "allergy"
    if re.search(r"\b(medication|medicines?|drugs?)\b", low):      # not 'medical history'!
        return "medicine"
    return "lab" if kind == "lab" else "condition"


def extract_value(text: str) -> str:
    """The dose ('162.5 mg twice daily') if there is one, otherwise ''. Lab rows are left to the lab comparison."""
    match = DOSE.search(text)
    return match.group(0).lower() if match else ""


def build_ledger(rows: list[dict], concept_of: list, kind_of: dict, meta: dict) -> list[dict]:
    """rows: sentences with status, subject, time (predicted or from the key). concept_of: a concept per row or None.
    kind_of: concept -> kind. meta: file -> {'date', 'origin'}. Sentences with no concept are left out."""
    ledger = []
    for row, concept in zip(rows, concept_of):
        if concept is None:
            continue
        info = meta.get(row["file"], {})
        ledger.append({"id": row["id"], "patient": row["patient"], "file": row["file"], "concept": concept,
                       "topic": topic_of(row["heading"], kind_of.get(concept, "condition")),
                       "status": row["status"], "subject": row["subject"], "time": row["time"],
                       "value": extract_value(row["text"]), "date": info.get("date"), "origin": info.get("origin"),
                       "text": row["text"]})
    return ledger


def _group_key(claim: dict):
    """Claims are comparable when they are about the same concept. Every allergy compares with every other allergy,
    so 'Aspirin' (allergy) can meet 'No known drug allergies'."""
    if claim["topic"] == "allergy":
        return (claim["patient"], "allergy")
    return (claim["patient"], claim["topic"], claim["concept"])


def _differences(a: dict, b: dict) -> list[str]:
    out = []
    if a["topic"] == "allergy":
        # 'Aspirin' (present) and 'Codeine' (present) agree that the patient has allergies; only 'none' vs 'some' differ
        if a["status"] != b["status"]:
            out.append("status")
        return out
    for field in ("status", "subject", "time", "value"):
        if a[field] != b[field]:
            out.append(field)
    return out


def candidate_pairs(ledger: list[dict]) -> list[dict]:
    """Every pair of claims from different letters, about the same thing, that differ in status, who, when or dose.
    Lab rows are not compared here: a new reading is expected to differ."""
    groups: dict = {}
    for claim in ledger:
        if claim["topic"] != "lab":
            groups.setdefault(_group_key(claim), []).append(claim)
    pairs = []
    for members in groups.values():
        for a, b in combinations(members, 2):
            if a["file"] == b["file"]:
                continue
            differs = _differences(a, b)
            if not differs:
                continue
            first, second = sorted((a, b), key=lambda c: (c["date"] is None, c["date"] or "", c["file"]))
            pairs.append({"first": first["id"], "second": second["id"], "patient": a["patient"], "concept": a["concept"],
                          "differs": differs, "undated": a["date"] is None or b["date"] is None,
                          "origins": [first["origin"], second["origin"]]})
    return pairs
