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
    elif by_status["present"] or by_status["denied"]:
        said = "present" if by_status["present"] else "denied"
        group = by_status[said]
        dates = sorted({r["date"] for r in group if r["date"]})
        span = "" if not dates else f" on {dates[0]}" if len(dates) == 1 else f" from {dates[0]} to {dates[-1]}"
        verb = "say the patient has it" if said == "present" else "say the patient does not have it"
        if conflicts:
            lines.append(f"{'YES' if said == 'present' else 'NO'}: {len(group)} claim(s) {verb}{span}. "
                         f"But {len(conflicts)} verified conflict(s) with other letters involve these claims (shown above). A person should decide.")
        else:
            lines.append(f"{'YES' if said == 'present' else 'NO'}, no conflict: {len(group)} claim(s) {verb}{span}.")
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


# ---------------------------------------------------------------- the router's four kinds of question
import calendar
import re
from collections import Counter

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTH = "(" + "|".join(_MONTHS) + ")"
_YEAR = r"((?:19|20)\d\d)"
_WHEN = rf"(?:{_MONTH}\s+)?{_YEAR}"


def _span(month, year):
    """First and last day (ISO) of a month, or of a whole year when the month is missing."""
    y = int(year)
    if month:
        m = _MONTHS[month.lower()]
        return f"{y}-{m:02d}-01", f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
    return f"{y}-01-01", f"{y}-12-31"


def parse_time(question: str) -> dict | None:
    """What the question says about time, as {'from': iso, 'to': iso, 'pick': 'newest'|'oldest'} (any of them), or None.
    'before 2024' -> to 2023-12-31. 'after March 2025' -> from 2025-04-01. 'in 2023' -> the whole year. 'latest' -> pick newest."""
    q = question.lower()
    out = {}
    m = re.search(rf"between\s+{_WHEN}\s+and\s+{_WHEN}", q)
    if m:
        out["from"], out["to"] = _span(m.group(1), m.group(2))[0], _span(m.group(3), m.group(4))[1]
    else:
        m = re.search(rf"\b(?:before|until|prior to|up to)\s+(?:the end of\s+)?{_WHEN}", q)
        if m:
            first = _span(m.group(1), m.group(2))[0]
            out["to"] = f"{int(first[:4]) - 1}-12-31" if first[5:] == "01-01" else _prev_day(first)
        m = re.search(rf"\b(?:after)\s+{_WHEN}", q)
        if m:
            out["from"] = _next_day(_span(m.group(1), m.group(2))[1])
        m = re.search(rf"\b(?:since|from)\s+{_WHEN}", q)
        if m:
            out["from"] = _span(m.group(1), m.group(2))[0]
        m = re.search(rf"\bas of\s+{_WHEN}", q)
        if m:
            out["to"] = _span(m.group(1), m.group(2))[1]
        if not out:
            m = re.search(rf"\b(?:in|during|of|for|on)\s+(?:the\s+)?(?:\d{{1,2}}\s+)?{_WHEN}", q)
            if m:
                out["from"], out["to"] = _span(m.group(1), m.group(2))
    if re.search(r"\b(latest|newest|most recent)\b", q):
        out["pick"] = "newest"
    elif re.search(r"\b(earliest|oldest|first)\b", q):
        out["pick"] = "oldest"
    return out or None


def _next_day(iso):
    import datetime
    return str(datetime.date.fromisoformat(iso) + datetime.timedelta(days=1))


def _prev_day(iso):
    import datetime
    return str(datetime.date.fromisoformat(iso) - datetime.timedelta(days=1))


def _in_range(date, window):
    return bool(date) and ("from" not in window or date >= window["from"]) and ("to" not in window or date <= window["to"])


def apply_time(rows: list[dict], window: dict) -> tuple[list[dict], int]:
    """Keep the claims inside the window (rows need a 'date'). Undated claims cannot be placed in time, so they are dropped
    and counted. 'pick' keeps only the claims of the newest or oldest letter that is left."""
    undated = sum(1 for r in rows if not r.get("date"))
    kept = [r for r in rows if r.get("date") and _in_range(r["date"], window)] if ("from" in window or "to" in window) else [r for r in rows if r.get("date")]
    if window.get("pick") and kept:
        target = max(r["date"] for r in kept) if window["pick"] == "newest" else min(r["date"] for r in kept)
        kept = [r for r in kept if r["date"] == target]
    return kept, undated


def pair_in_window(pair: dict, window: dict, kept_dates: set) -> bool:
    """A pair stays when both of its letters are inside the window; for 'pick' when it touches a kept date."""
    dates = (pair["a"].get("date"), pair["b"].get("date"))
    if "from" in window or "to" in window:
        if not all(_in_range(d, window) for d in dates):
            return False
    if window.get("pick"):
        return any(d in kept_dates for d in dates)
    return True


RELATIVES = ("grandmother", "grandfather", "brother", "sister", "mother", "father", "sibling", "son", "daughter", "parent", "uncle", "aunt")
_GENERIC = re.compile(r"\b(family|relatives?|run in the family|related)\b", re.IGNORECASE)


def relative_words(question: str) -> list[str] | None:
    """The relatives a question names ('brother'), [] for 'the family' in general, or None when it names no one."""
    q = question.lower()
    named = [w for w in RELATIVES if re.search(rf"\b{w}(?:s|'s)?\b", q)]
    if named:
        return named
    return [] if _GENERIC.search(q) else None


def context_text(row: dict, claims: dict) -> str:
    c = claims.get(row["id"], {})
    return f"{c.get('lead', '')} {c.get('heading', '')} {row['text']}".lower()


def filter_relatives(rows: list[dict], words: list[str], claims: dict) -> list[dict]:
    """Claims about a relative; with named words, only those whose sentence, heading or lead names one of them."""
    own = [r for r in rows if r["subject"] != "patient"]
    return [r for r in own if not words or any(w in context_text(r, claims) for w in words)]


def retrieve_topic(rows: list[dict], texts: list[str], query: str, search, k: int = 3):
    """Find the topic by search when the dictionary found none. `search(query, texts, k)` gives the indexes of the best texts.
    The concept is voted by the top hits (rank 1 counts 1, rank 2 counts 1/2, ...). Returns (concept or None, hit rows)."""
    hits = [rows[i] for i in search(query, texts, k)]
    votes = Counter()
    for rank, row in enumerate(hits, 1):
        votes[row["concept"]] += 1 / rank
    return (votes.most_common(1)[0][0] if votes else None), hits


def summarise_relatives(rows: list[dict], claims: dict) -> list[str]:
    if not rows:
        return ["NO claim about a relative matches (no relative is named for this topic, or none inside the time window)."]
    lines = [f"YES: {len(rows)} claim(s) are about a relative."]
    for r in sorted(rows, key=lambda r: (r["date"] or "", r["file"])):
        c = claims.get(r["id"], {})
        where = " > ".join(x.rstrip(":") for x in (c.get("lead"), c.get("heading")) if x)
        lines.append(f"  {where or '-'}: {r['text']!r}  [{r['file']}, {r['date']}, {r['origin']}]")
    return lines


def second_opinion(guess, linked, score, tau, near, gap=1.0, margin=0.0):
    """The linker checks a BM25 topic guess. Returns (concept, note); concept is None when we should refuse.

    linked/score: the linker's best concept among the patient's topics and its similarity. near: its closest, best first.
    gap/margin: how far the best is ahead of the second best, and the smallest gap we trust.
    - similarity at or above tau AND a clear gap: the linker's concept wins (it reads meaning, BM25 only reads words).
    - else the BM25 guess stands only if it is among the linker's closest concepts.
    - else refuse, so a lucky shared word ('blood') cannot pick the topic.
    """
    if score >= tau and gap >= margin:
        return linked, (f"the meaning link overruled the word match (similarity {score:.2f} >= {tau}, gap {gap:.2f})" if linked != guess
                        else f"the meaning link agrees (similarity {score:.2f})")
    if guess in [c for c, _ in near]:
        return guess, "the word match is among the meaning link's closest topics"
    return None, "the meaning link does not support the word match" + (" (too close to call)" if score >= tau else "")
