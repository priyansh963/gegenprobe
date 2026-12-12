"""The verifier: checks an answer before it is shown, and says "abstain" when it is not safe.

An answer says: these two quotes, from these two letters, with these dates and sources, differ in this way
(one of the five answers in reasons.py). The verifier does not trust it. It checks:
  evidence  1. each quote appears word for word in the stored letter it names; its heading and lead match the store
            2. each date and source matches what the store and the date reader say for that letter
            3. a verdict other than "cannot tell" needs both dates, and the earlier letter must come first
  readers   4. a second, independent reader (the pair model) gives the same answer
            5. the NLI model does not strongly disagree: it must not see a contradiction where we said
               "no real difference", nor an entailment where we said "real conflict"
Any failed check means "abstain": a human should look. Nothing here decides the answer; it only refuses to pass on a bad one.
The primary reader that produced the answer (rules) is NOT used as the second opinion, or the check would agree with itself.
"""
import re

VERIFIED = "verified"
ABSTAIN_EVIDENCE = "abstain: evidence does not match"
ABSTAIN_READERS = "abstain: readers disagree"


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sentences(letter_text: str) -> set[str]:
    """Every whole line and every whole sentence of the letter. A quote has to be one of these, not a piece of one:
    'T2DM.' is a piece of 'No history of T2DM.', and passing it would let a denial turn into a present claim."""
    found = set()
    for line in letter_text.splitlines():
        line = _squash(line)
        if line:
            found.add(line)
            found.update(_squash(part) for part in re.split(r"(?<=[.!?])\s+", line) if part.strip())
    return found


def quote_in_letter(quote: str, letter_text: str) -> bool:
    return bool(quote) and _squash(quote) in _sentences(letter_text)


def context_problems(claim: dict, side: str, stored: dict | None) -> list[str]:
    """The heading and the line above a sentence ('Family history' / 'Brother') can change who it is about, so they travel with
    the quote. Many letters have no heading line (the referral is plain prose), so a heading cannot be looked up in the letter.
    What can be checked: the answer carries the same heading and lead the store holds for that sentence."""
    if stored is None:
        return []
    out = []
    if (claim.get("heading") or "") != (stored.get("heading") or ""):
        out.append(f"heading {side} differs from the stored one")
    if (claim.get("lead") or "") != (stored.get("lead") or ""):
        out.append(f"lead {side} differs from the stored one")
    return out


def evidence_problems(answer: dict, evidence: dict | None) -> list[str]:
    """evidence: {'text': {file: letter text}, 'meta': {file: {'date', 'origin'}}, 'claims': {id: stored claim}} or None when no letters
    are available. 'claims' is optional; with it the heading and lead of each quote are checked too."""
    problems = []
    a, b = answer["a"], answer["b"]
    if answer["label"] != "cannot tell" and (not a.get("date") or not b.get("date")):
        problems.append("a date is missing but the answer is not 'cannot tell'")
    if a.get("date") and b.get("date") and a["date"] > b["date"]:
        problems.append("the later letter is listed first")
    if evidence is not None:
        for side, claim in (("a", a), ("b", b)):
            text = evidence["text"].get(claim.get("file"))
            if text is None or not quote_in_letter(claim["text"], text):
                problems.append(f"quote {side} is not in letter {claim.get('file')}")
            problems.extend(context_problems(claim, side, (evidence.get("claims") or {}).get(claim.get("id"))))
            meta = evidence["meta"].get(claim.get("file"), {})
            if (claim.get("date") or None) != (meta.get("date") or None):
                problems.append(f"date {side} does not match the letter")
            if claim.get("origin") != meta.get("origin"):
                problems.append(f"source {side} does not match the letter")
    return problems


def reader_problems(answer: dict, signals: dict, use_pair: bool = True, use_nli: bool = True) -> list[str]:
    problems = []
    if use_pair and signals["pair"] != answer["label"]:
        problems.append(f"the second reader says '{signals['pair']}'")
    nli = signals["nli"]
    best = max(nli, key=nli.get)
    if not use_nli:
        return problems
    if answer["label"] == "no real difference" and best == "contradiction":
        problems.append("NLI sees a contradiction")
    if answer["label"] == "real conflict" and best == "entailment":
        problems.append("NLI sees the two claims agree")
    return problems


def verify(answer: dict, evidence: dict | None, signals: dict, use_pair: bool = True, use_nli: bool = True) -> dict:
    """use_pair and use_nli switch the two reader checks off, for the ablation."""
    evidence_issues = evidence_problems(answer, evidence)
    reader_issues = reader_problems(answer, signals, use_pair, use_nli)
    if evidence_issues:
        verdict = ABSTAIN_EVIDENCE
    elif reader_issues:
        verdict = ABSTAIN_READERS
    else:
        verdict = VERIFIED
    return {"verdict": verdict, "evidence": evidence_issues, "readers": reader_issues}
