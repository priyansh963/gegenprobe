"""One question, end to end: patient + topic -> candidate pairs -> three readers -> answer -> verifier -> result.

The readers are passed in as plain functions so the same code runs with the real models (scripts/answer.py) and with
small stand-ins in the tests:
    read(items)        -> [(status, subject), ...]       items are {text, heading, lead}
    pair_reader(pairs) -> [label, ...]                   the fine-tuned pair model (the verifier's second opinion)
    nli_reader(pairs)  -> [{contradiction, entailment, neutral}, ...]
The rules reader gives the answer; the pair model and NLI only get to veto it (see verifier.py).
"""
from gegenprobe import ledger as ledger_mod
from gegenprobe import reasons, verifier


def select_pairs(saved: dict, patient: str, concept: str | None, allergy: bool = False) -> list[dict]:
    """The saved ledger's candidate pairs of one patient about one topic. Allergies are one group
    ('Aspirin' can meet 'No known drug allergies'), so an allergy question takes every allergy pair."""
    topic_of = {row["id"]: row for row in saved["ledger"]}
    out = []
    for pair in saved["pairs"]:
        if pair["patient"] != patient:
            continue
        first = topic_of[pair["first"]]
        if allergy:
            keep = first["topic"] == "allergy"
        else:
            keep = concept is not None and pair["concept"] == concept and first["topic"] != "allergy"
        if keep:
            out.append(pair)
    return out


def to_pair(pair: dict, ledger_rows: dict, claims: dict) -> dict:
    a = reasons.claim_view(ledger_rows[pair["first"]], claims)
    b = reasons.claim_view(ledger_rows[pair["second"]], claims)
    return {"id": f"{a['id']}|{b['id']}", "patient": pair["patient"], "concept": pair["concept"], "differs": pair["differs"],
            "a": a, "b": b}


def answer_pairs(pairs: list[dict], read, pair_reader, nli_reader, evidence: dict | None,
                 use_pair: bool = True, use_nli: bool = True) -> list[dict]:
    """Every stage's output for every pair, so the log can show how the decision was reached."""
    if not pairs:
        return []
    items = [{"text": c["text"], "heading": c.get("heading", ""), "lead": c.get("lead", "")} for p in pairs for c in (p["a"], p["b"])]
    labels = read(items)
    second = pair_reader(pairs)
    nli = nli_reader(pairs)
    records = []
    for i, pair in enumerate(pairs):
        fields = []
        for claim, (status, subject) in zip((pair["a"], pair["b"]), labels[2 * i:2 * i + 2]):
            fields.append({"status": status, "subject": subject, "value": ledger_mod.extract_value(claim["text"]), "date": claim.get("date")})
        label = reasons.policy(*fields)
        answer = {"label": label, "a": pair["a"], "b": pair["b"]}
        signals = {"pair": second[i], "nli": nli[i]}
        check = verifier.verify(answer, evidence, signals, use_pair, use_nli)
        records.append({"pair": pair, "fields": fields, "answer": label, "pair_model": second[i], "nli": nli[i],
                        "nli_reading": reasons.nli_to_class(nli[i]), "check": check})
    return records


def context_of(claim: dict) -> str:
    """Where in the letter a sentence sits: 'Family history > Brother'. It can change who the sentence is about."""
    return " > ".join(part.rstrip(":") for part in (claim.get("lead"), claim.get("heading")) if part)


def topic_claims(saved: dict, patient: str, concept: str | None, allergy: bool = False) -> list[dict]:
    """Every ledger row of this patient about the topic (not only the ones that ended up in a pair)."""
    rows = []
    for row in saved["ledger"]:
        if row["patient"] != patient:
            continue
        if allergy and row["topic"] == "allergy" or (not allergy and row["concept"] == concept and row["topic"] not in ("allergy", "lab")):
            rows.append(row)
    return sorted(rows, key=lambda r: (r["date"] is None, r["date"] or "", r["file"]))


def _where(row: dict) -> str:
    return f"{row['date'] or 'no date'}, {row['origin']}"


def summarise(rows: list[dict], records: list[dict]) -> list[str]:
    """A few plain lines for a person who asked one question. Uses the ledger's labels (one reader), and the verdicts of the
    pair answers, so a conflict is only called a conflict when a verified answer says so."""
    if not rows:
        return ["No letter mentions this topic."]
    own = [r for r in rows if r["subject"] == "patient"]
    relative = [r for r in rows if r["subject"] != "patient"]
    lines = []
    by_status = {s: [r for r in own if r["status"] == s] for s in ("present", "denied", "suspected")}
    verified = [r for r in records if r["check"]["verdict"] == verifier.VERIFIED]
    stopped = [r for r in records if r["check"]["verdict"] != verifier.VERIFIED]
    conflicts = [r for r in verified if r["answer"] == "real conflict"]
    if by_status["present"] and by_status["denied"]:
        latest = max(own, key=lambda r: (r["date"] or "", r["file"]))
        lines.append(f"CONFLICT: {len(by_status['present'])} letter claim(s) say present and {len(by_status['denied'])} say denied for the patient. "
                     f"The newest ({_where(latest)}) says {latest['status']}. A person should decide.")
        if not conflicts:
            lines.append("  (no pair answer was verified as a conflict, so treat this as unconfirmed)")
    elif by_status["present"]:
        dates = [r["date"] for r in by_status["present"] if r["date"]]
        span = f" from {dates[0]} to {dates[-1]}" if dates else ""
        lines.append(f"YES, no conflict: {len(by_status['present'])} claim(s) say the patient has it{span}.")
    elif by_status["denied"]:
        lines.append(f"NO, no conflict: {len(by_status['denied'])} claim(s) say the patient does not have it.")
    elif by_status["suspected"]:
        lines.append("ONLY SUSPECTED: no letter states it as fact.")
    else:
        lines.append("Nothing about the patient's own condition; only relatives or none.")
    if by_status["suspected"] and (by_status["present"] or by_status["denied"]):
        lines.append(f"  also {len(by_status['suspected'])} claim(s) say only 'suspected'.")
    if relative:
        lines.append(f"A relative is named in {len(relative)} claim(s). These are kept apart from the patient's own.")
    if stopped:
        lines.append(f"{len(stopped)} pair answer(s) were sent to a human by the verifier.")
    return lines
