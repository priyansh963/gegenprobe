"""A history question ("what is the patient's medical history?") answered straight from the claim ledger, with no model.

The engine so far answers one topic at a time. A doctor's first question is usually broader: what does this patient have, take and avoid?
This module answers it by reading the ledger: for every topic it keeps the NEWEST record (by letter date), says what that record states
(present / suspected / denied), and quotes it with its file and date. It adds nothing that is not in a letter.

  is_history(question)        strict rule: only broad questions that name no topic; a question that names a condition, a medicine,
                              a drug class or an allergy keeps going to the topic engine (so the 50 test questions are unchanged)
  summarize(saved, patient)   the structured history (also what the chat view hands to its language model)
  lines_of(summary)           the plain-language answer
"""
import re

from gegenprobe import concepts

BROAD = [
    r"\b(medical|health)?\s*(history|summary|background)\b",
    r"\bwhat\b.*\b(conditions?|problems?|diagnos[ei]s|illness(es)?|diseases?)\b",
    r"\bwhat\b.*\bmedic(ines?|ations?)\b.*\b(on|taking|takes|prescribed)\b",
    r"\b(current|all)\s+(medic(ines?|ations?)|medicines)\b",
    r"\b(summari[sz]e|summary of)\b",
    r"\btell me about (the )?(patient|P\d+)\b",
]
# a broad question is only broad if it names no topic
NARROW = [r"\ballerg", r"\bconflict", r"\bcontradict", r"\bdisagree", r"\blinked|related|connected", r"\bup to\b|\buntil\b|\b(19|20)\d\d\b|\blatest\b|\bfirst\b|\blast\b", r"\bbefore\b", r"\bafter\b", r"\bsince\b", r"\bfather|mother|brother|sister|family\b"]


def is_history(question: str) -> bool:
    q = question.lower()
    if any(re.search(p, q) for p in NARROW):
        return False
    if concepts.link_class(question) or concepts.link_dictionary(question):
        return False
    return any(re.search(p, q) for p in BROAD)


def summarize(saved: dict, patient: str) -> dict:
    """{'conditions': [...], 'medicines': [...], 'allergies': [...], 'family': [...]} Each entry: the newest record of that topic."""
    rows = [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"]
    compare = {p["concept"] for p in saved["pairs"] if p["patient"] == patient}
    groups: dict[tuple, list] = {}
    for r in rows:
        kind = "family" if r["subject"] != "patient" else {"condition": "conditions", "medicine": "medicines", "allergy": "allergies"}[r["topic"]]
        groups.setdefault((kind, r["concept"], r["text"] if kind == "family" else ""), []).append(r)
    out = {"conditions": [], "medicines": [], "allergies": [], "family": []}
    for (kind, concept, _), items in groups.items():
        newest = max(items, key=lambda r: (r["date"] or "", r["id"]))
        out[kind].append({"concept": concept, "status": newest["status"], "date": newest["date"], "file": newest["file"], "id": newest["id"],
                          "text": newest["text"], "records": len(items), "to_compare": concept in compare})
    for entries in out.values():
        entries.sort(key=lambda e: (e["status"] == "denied", e["concept"]))
    return out


SECTIONS = [("conditions", "Conditions"), ("medicines", "Medicines"), ("allergies", "Allergies"), ("family", "Family history")]


def _line(e) -> str:
    state = {"present": "", "suspected": " (suspected)", "denied": " (ruled out)"}.get(e["status"], f" ({e['status']})")
    flag = "  [records differ: see the conflict overview]" if e["to_compare"] else ""
    return f"- {e['concept']}{state}: “{e['text']}” {e['file']}, {e['date'] or 'no date'}{flag}"


def lines_of(summary: dict) -> list[str]:
    lines = []
    for key, title in SECTIONS:
        if summary[key]:
            lines += [f"{title}:"] + [_line(e) for e in summary[key]]
    return lines or ["No claims found in this patient's letters."]
