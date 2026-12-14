"""Check a language model's answer against the patient's claim records. No language model is used here.

The model answers from all the letters and returns a verdict, a list of items and a text. The checker compares that with the
ledger (the claims the evidence system read from the same letters) and reports:

  problems   the answer may be wrong or incomplete: an item no letter records, an item the letters only deny, a yes/no that
             does not match the records, a dose that is in no letter, a current medicine or condition the list left out
  conflicts  the letters themselves disagree about something the question or the answer is about
It never rewrites the answer. status: agrees | warning | not_checked (no known topic to compare).
"""
import re
from dataclasses import dataclass, field

from gegenprobe import concepts

DOSE_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mg|mcg|ml|g|units?)\b", re.IGNORECASE)
FAMILY = re.compile(r"\b(family|mother|mum|mom|father|dad|brother|sister|parent|relative)s?\b", re.IGNORECASE)


@dataclass
class Check:
    status: str
    problems: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    topics: list = field(default_factory=list)     # what was compared
    evidence: list = field(default_factory=list)   # ledger rows of those topics: the additional retrieval


def _known(name) -> str | None:
    c = concepts.link_dictionary(str(name))
    return c if c in concepts.CONCEPTS and concepts.CONCEPTS[c][0] != "lab" and c != "drug allergy" else None


def _quote(row) -> str:
    return f"\"{row['text']}\" ({row['file']}, {row['date'] or 'no date'})"


def check(saved: dict, patient: str, question: str, verdict: str, items: list, text: str, sentences: list) -> Check:
    rows = [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"]
    by: dict = {}
    for r in rows:
        by.setdefault(r["concept"], []).append(r)
    asked = [c for c in dict.fromkeys(c for *_, c in concepts.find_names(question)) if _known(c)]
    group = concepts.link_class(question)
    if group:
        asked += [c for c in group[1] if c in by and c not in asked]
    named = [c for c in dict.fromkeys(_known(i) for i in items) if c]
    about_family = bool(FAMILY.search(question))
    out = Check("not_checked")
    own = lambda c, *status: [r for r in by.get(c, []) if r["subject"] == "patient" and r["status"] in status]

    # 1. items the records do not support
    for c in named if verdict in ("yes", "list", "conflicting") else []:      # in a "no" answer an item is not claimed as had
        if c not in by:
            out.problems.append(f"the answer names {c}, which no letter records")
        elif not about_family and not own(c, "present", "suspected"):
            what = "the letters only rule it out" if own(c, "denied") else "only a relative is recorded with it"
            out.problems.append(f"the answer counts {c} as the patient's, but {what}")

    # 2. yes/no against the records (only for topics named in the question)
    if verdict in ("yes", "no", "not_in_letters") and asked and not about_family:
        has = [c for c in asked if own(c, "present", "suspected")]
        if verdict == "yes" and not has and "allerg" not in question.lower():
            out.problems.append(f"the answer says yes, but no letter records {', '.join(asked)} for the patient")
        if verdict in ("no", "not_in_letters") and has and not (group is None and "allerg" in question.lower()):
            out.problems.append(f"the answer says {verdict.replace('_', ' ')}, but the letters record {', '.join(has)}: {_quote(own(has[0], 'present', 'suspected')[0])}")

    # 3. doses that are in no letter
    letters = " ".join(s["text"] for s in sentences)
    real = {float(n) for n in DOSE_NUMBER.findall(letters)}
    for n in DOSE_NUMBER.findall(text):
        if float(n) not in real:
            out.problems.append(f"the answer gives a dose of {n}, which is in no letter")

    # 4. what a list left out
    kinds = {concepts.CONCEPTS[c][0] for c in named}
    if verdict == "list" and not about_family and kinds in ({"medicine"}, {"condition"}):
        kind = next(iter(kinds))
        have = [c for c, rs in by.items() if _known(c) and concepts.CONCEPTS[c][0] == kind and any(r["topic"] == kind for r in own(c, "present"))]
        if group:
            have = [c for c in have if c in group[1]]
        missed = sorted(set(have) - set(named))
        if missed:
            out.problems.append(f"the records also have these {kind}s, which the answer leaves out: {', '.join(missed)}")

    # 5. conflicts inside the letters
    topics = list(dict.fromkeys(asked + named))
    allergy = "allerg" in question.lower()
    for c in topics:
        yes, no = own(c, "present"), own(c, "denied")
        if yes and no:
            out.conflicts.append(f"{c}: {_quote(yes[-1])} against {_quote(no[-1])}")
        doses = sorted({r["value"] for r in yes if r.get("value")})
        if len({DOSE_NUMBER.findall(d)[0] for d in doses if DOSE_NUMBER.findall(d)}) > 1:
            out.conflicts.append(f"{c}: the letters give different doses ({'; '.join(doses)})")
    if allergy:
        named_allergy = [r for r in rows if r["topic"] == "allergy" and r["status"] == "present" and r["concept"] != "drug allergy"]
        none_known = [r for r in rows if r["concept"] == "drug allergy" and r["status"] == "denied"]
        if named_allergy and none_known:
            out.conflicts.append(f"allergies: {_quote(named_allergy[-1])} against {_quote(none_known[-1])}")
        topics += [r["concept"] for r in named_allergy if r["concept"] not in topics]

    out.topics = topics
    out.evidence = [r for r in rows if r["concept"] in topics or (allergy and r["topic"] == "allergy")]
    if out.problems or out.conflicts:
        out.status = "warning"
    elif topics or allergy:
        out.status = "agrees"
    return out
