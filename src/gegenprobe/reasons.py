"""Why do two claims differ? Five answers, and the pieces to decide between them.

For a candidate pair (two claims about the same thing in different letters) the answer is one of:
    real conflict          same person, one letter says present, the other says denied
    different context      one claim is about the patient, the other about a relative
    different dose or use  both say present, but the dose differs
    cannot tell            a letter has no date, so we cannot say which is newer (or a claim is only suspected)
    no real difference     same status, subject and dose; only the wording or time differs

The labelling POLICY (approved by Priyansh, 12 Dec 2026) is the five checks in `policy`, first match wins.
It reproduces every label the key gives (308 of 308 on train and tune), and it labels the pairs the key leaves open.
Because the policy reads the same fields a rule reader uses, the rules reader would score perfectly on policy labels
if its fields were right. That is why the hand-written hard pairs are the main exam.
"""
import json
from pathlib import Path

from gegenprobe import ledger as ledger_mod

CLASSES = ["real conflict", "different context", "different dose or use", "cannot tell", "no real difference"]


def _value(claim: dict) -> str:
    return (claim.get("value") or "").lower().strip()


def policy(a: dict, b: dict) -> str:
    """a, b: dicts with status, subject, value and date (date is '' or None when the letter has none)."""
    if not a.get("date") or not b.get("date"):
        return "cannot tell"
    if "suspected" in (a["status"], b["status"]):
        return "cannot tell"           # our own addition: an unproven claim cannot make a conflict. Never occurs in the key.
    if a["subject"] != b["subject"]:
        return "different context"
    if a["status"] != b["status"]:
        return "real conflict"
    if _value(a) != _value(b):
        return "different dose or use"
    return "no real difference"


def claim_view(row: dict, claims_by_id: dict) -> dict:
    """A ledger row plus its heading and the line above, which the status reader needs."""
    source = claims_by_id[row["id"]]
    return {"id": row["id"], "file": row["file"], "text": row["text"], "heading": source["heading"], "lead": source["lead"],
            "date": row["date"], "origin": row["origin"], "status": row["status"], "subject": row["subject"],
            "value": row["value"]}


def label_ledger_pairs(split: str, key_dir: str = "data/key", runs_dir: str = "runs") -> list[dict]:
    """Candidate pairs of one split with a label and where it came from: 'planted' (the key names the pair),
    'inherited' (the same fact repeated in another letter, so the planted pair's label applies) or 'policy'."""
    saved = json.load(open(f"{runs_dir}/ledger_{split}_key_dictionary.json"))
    claims = {r["id"]: r for r in map(json.loads, open(f"data/claims_{split}.jsonl"))}
    rows = {r["id"]: r for r in saved["ledger"]}
    plants = {}
    for path in sorted(Path(key_dir).glob("P*.json")):
        key = json.loads(path.read_text())
        if key["split"] == split:
            for plant in key["plants"]:
                plants[frozenset(plant["statements"])] = plant["type"]

    def signature(r):
        return (r["patient"], r["concept"], r["topic"], r["status"], r["subject"], r["time"], r["value"], r["date"] is None)

    inherited: dict = {}
    for ids, kind in plants.items():
        first, second = sorted(ids)
        if first in rows and second in rows:
            inherited.setdefault(frozenset((signature(rows[first]), signature(rows[second]))), set()).add(kind)
    out = []
    for pair in saved["pairs"]:
        a, b = rows[pair["first"]], rows[pair["second"]]
        ids = frozenset((pair["first"], pair["second"]))
        sig = frozenset((signature(a), signature(b)))
        if ids in plants:
            label, source = plants[ids], "planted"
        elif sig in inherited and len(inherited[sig]) == 1:
            label, source = next(iter(inherited[sig])), "inherited"
        else:
            label, source = policy(a, b), "policy"
        out.append({"id": f"{a['id']}|{b['id']}", "patient": a["patient"], "concept": pair["concept"],
                    "label": label, "source": source,
                    "a": claim_view(a, claims), "b": claim_view(b, claims)})
    return out


def claim_text(claim: dict) -> str:
    """What a pair model sees for one claim: the sentence, its letter's date and who supplied the letter."""
    return f"{claim['text']} [{claim.get('date') or 'no date'}, {claim.get('origin') or 'unknown'}]"


def nli_text(claim: dict, context: bool = True) -> str:
    """What the NLI model sees for one claim. With context, the heading and the line above come first
    ('[On review] Ruled out: Stroke.'), because 'Stroke.' alone reads as a statement that the patient had one."""
    if not context:
        return claim["text"]
    prefix = " ".join(part for part in (f"[{claim['heading']}]" if claim.get("heading") else "", claim.get("lead") or "") if part)
    return f"{prefix} {claim['text']}".strip()


def pair_input(pair: dict) -> tuple[str, str]:
    return claim_text(pair["a"]), claim_text(pair["b"])


def predict_rules(pairs: list[dict], read) -> list[str]:
    """The rules reader: read each claim's status and subject with `read` (a function from a list of
    {text, heading, lead} to a list of (status, subject)), take the dose with a pattern, then apply the policy."""
    items = [{"text": c["text"], "heading": c.get("heading", ""), "lead": c.get("lead", "")}
             for p in pairs for c in (p["a"], p["b"])]
    labels = read(items)
    out = []
    for i, p in enumerate(pairs):
        fields = []
        for claim, (status, subject) in zip((p["a"], p["b"]), labels[2 * i:2 * i + 2]):
            fields.append({"status": status, "subject": subject, "value": ledger_mod.extract_value(claim["text"]),
                           "date": claim.get("date")})
        out.append(policy(*fields))
    return out


def nli_to_class(probabilities: dict) -> str:
    """The plain reading of an NLI model: contradiction means conflict, entailment means no real difference,
    neutral means the claims are about different things (we call that different context). NLI cannot see doses or dates."""
    best = max(probabilities, key=probabilities.get)
    return {"contradiction": "real conflict", "entailment": "no real difference", "neutral": "different context"}[best]
