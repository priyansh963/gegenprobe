"""Questions that need more than one lookup: a typed plan, then a step-by-step run.

A plan is a short list of steps. Each step names an operation and says what it takes from earlier steps, so the log shows how
the answer was built. Four kinds of question (rule patterns find them; the dictionary, the class table and the time rules fill
the slots):

  anchored   'What medicines was P01 on when the anaemia was first recorded?'
             1 ANCHOR  date of the first letter that records the event      2 WINDOW  letters around that date
             3 TARGET  the claims about the thing asked for in that window  4 ANSWER
  class      'Are P01's blood pressure drugs consistent across letters?'
             1 MEMBERS the drugs of that class that the letters contain     2 CHECK each one (conflict check)   3 ANSWER
  relative   'Does the brother's high blood pressure match the patient's?'
             1 OWN the patient's claims   2 RELATIVE the relative's claims   3 COMPARE
  overview   'Which topics have conflicts in P01's letters?'
             1 TOPICS every topic of the patient   2 CHECK each one that has candidate pairs   3 COLLECT the verified conflicts

The planner needs no model. The per-topic conflict check is done by a `backend` (the models live there), so the planner is
tested with a fake one. A letter's date is the date of the LETTER, so 'first recorded' means 'first letter that records it'.
"""
import re
from dataclasses import dataclass, field

from gegenprobe import concepts, pipeline


@dataclass(frozen=True)
class Step:
    op: str
    detail: str


@dataclass(frozen=True)
class Plan:
    kind: str                       # anchored | class | relative | overview
    steps: tuple[Step, ...]
    slots: dict = field(default_factory=dict, compare=False)


@dataclass
class Result:
    trace: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    data: dict = field(default_factory=dict)


# ------------------------------------------------------------------ finding the plan
_CONNECTOR = re.compile(r"\b(when|at the time of|at the time|once|after|following|before|prior to|since)\b", re.IGNORECASE)
_MEDICINE = re.compile(r"\b(medicines?|medications?|drugs?|pills?|tablets?|meds?|doses?|dosage|prescri\w+)\b", re.IGNORECASE)
_CONDITION = re.compile(r"\b(conditions?|diagnos[ei]s|diseases?|illness(?:es)?|problems?)\b", re.IGNORECASE)
_AGREE = re.compile(r"\b(consistent\w*|inconsistent\w*|agree\w*|conflict\w*|contradict\w*|change[ds]?|differ\w*|same|match\w*|stable|switch\w*|vary|varies)\b", re.IGNORECASE)
_COMPARE = re.compile(r"\b(same(?: \w+)? as|same|match\w*|like the patient|also|too|as well|both|compar\w*|similar|in common|shar\w+|run in)\b", re.IGNORECASE)
_CONFLICT = re.compile(r"\b(conflict\w*|contradict\w*|disagree\w*|inconsisten\w*)\b", re.IGNORECASE)
_OVERVIEW = re.compile(r"\b(which|what|where|list|any|all|every|overview|summar\w*|show|find|give)\b", re.IGNORECASE)
_DOC_TYPES = [("discharge", re.compile(r"\b(discharge|admission)\b", re.IGNORECASE)), ("referral", re.compile(r"\breferral\b", re.IGNORECASE)),
              ("follow_up", re.compile(r"\bfollow[- ]?up\b", re.IGNORECASE)), ("clinic_note", re.compile(r"\bclinic\s+(note|visit)s?\b", re.IGNORECASE)),
              ("lab_report", re.compile(r"\blab(oratory)?\s+(report|result)s?\b", re.IGNORECASE)),
              ("medicine_list", re.compile(r"\b(medicine|medication)\s+list\b", re.IGNORECASE))]
_EVERYTHING = re.compile(r"\b(everything|anything|what (?:was|were|is|has|have|happened|changed)|history|findings?|recorded|written|noted|mentioned|listed)\b", re.IGNORECASE)
_FIRST = re.compile(r"\b(first|earliest|initial\w*|originally)\b", re.IGNORECASE)
_LATEST = re.compile(r"\b(latest|last|most recent|newest|recent\w*)\b", re.IGNORECASE)


def _target_of(text: str):
    """What the question asks about: ('concept', name) | ('class', name) | ('topic', 'medicine'/'condition'/'allergy') | None."""
    cls = concepts.link_class(text)
    if cls:
        return ("class", cls[0])
    names = concepts.find_names(text)
    if names:
        return ("concept", names[0][2])
    if "allerg" in text.lower():
        return ("topic", "allergy")
    if _MEDICINE.search(text):
        return ("topic", "medicine")
    if _CONDITION.search(text):
        return ("topic", "condition")
    if _EVERYTHING.search(text):
        return ("topic", "all")
    return None


def _doc_anchor(text: str):
    for name, pattern in _DOC_TYPES:
        if pattern.search(text):
            return name
    return None


def make_plan(question: str) -> Plan | None:
    """The plan for a multi-step question, or None when no pattern fits (the caller then answers it as one step)."""
    q = question.strip()
    has_concept, has_class = bool(concepts.find_names(q)), concepts.link_class(q) is not None
    relatives = pipeline.relative_words(q)
    # 1 overview: asks about conflicts but names no single topic
    if _CONFLICT.search(q) and _OVERVIEW.search(q) and not has_concept and not has_class and relatives is None:
        return Plan("overview", (Step("TOPICS", "every topic in the patient's letters"),
                                 Step("CHECK", "run the conflict check on each topic that has candidate pairs"),
                                 Step("COLLECT", "list the topics with a verified conflict")))
    # 2 patient versus relative
    if relatives is not None and _COMPARE.search(q) and has_concept:
        topic = concepts.find_names(q)[0][2]
        return Plan("relative", (Step("OWN", f"the patient's own claims about {topic}"),
                                 Step("RELATIVE", f"claims about {', '.join(relatives) or 'any relative'} for {topic}"),
                                 Step("COMPARE", "same topic in both? statuses and dates")),
                    {"topic": topic, "words": relatives})
    # 3 a drug class, then each member
    if has_class and _AGREE.search(q) and not _CONNECTOR.search(q):
        name = concepts.link_class(q)[0]
        return Plan("class", (Step("MEMBERS", f"the '{name}' drugs that the patient's letters contain"),
                              Step("CHECK", "run the conflict check on each one"),
                              Step("ANSWER", "consistent or not, with the differences")), {"class": name})
    # 4 anchored in time by an event
    match = _CONNECTOR.search(q)
    if match:
        before, after = q[:match.start()], q[match.end():]
        anchor_names = concepts.find_names(after)
        doc = None if anchor_names else _doc_anchor(after)
        target = _target_of(before)
        if (anchor_names or doc) and target:
            relation = match.group(1).lower()
            which = "latest" if _LATEST.search(after) and not _FIRST.search(after) else "first"
            anchor, kind = (anchor_names[0][2], "concept") if anchor_names else (doc, "letter")
            what = f"records {anchor}" if kind == "concept" else f"is a {anchor.replace('_', ' ')}"
            return Plan("anchored", (Step("ANCHOR", f"date of the {which} letter that {what}"),
                                     Step("WINDOW", f"'{relation}' that date"),
                                     Step("TARGET", f"claims about {target[1]} inside the window"),
                                     Step("ANSWER", "status, dose and any change")),
                        {"anchor": anchor, "anchor_kind": kind, "which": which, "relation": relation, "target": target})
    return None


# ------------------------------------------------------------------ running it
def window_for(relation: str, date: str) -> dict:
    if relation in ("when", "at the time", "at the time of", "once"):
        return {"to": date, "pick": "newest"}                  # the newest letter on or before the event's date
    if relation in ("after", "following"):
        return {"from": pipeline._next_day(date)}
    if relation in ("before", "prior to"):
        return {"to": pipeline._prev_day(date)}
    return {"from": date}                                       # since


def _own_present(rows):
    return [r for r in rows if r["status"] == "present" and r["subject"] == "patient" and r.get("date")]


def _rows_of_target(saved, patient, target, present_concepts):
    kind, name = target
    if kind == "concept":
        return pipeline.topic_claims(saved, patient, name)
    if kind == "class":
        members = concepts.DRUG_CLASSES[name][1]
        return [r for c in members if c in present_concepts for r in pipeline.topic_claims(saved, patient, c)]
    if name == "allergy":
        return pipeline.topic_claims(saved, patient, None, True)
    if name == "all":
        return [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"]
    return [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] == name]


def _describe(row, claims):
    where = pipeline.context_of(claims.get(row["id"], {}))
    return f"{row['concept']}: {row['status']}{', ' + row['value'] if row['value'] else ''} ({row['file']}, {row['date']}){'  [' + where + ']' if where else ''}"


def execute(plan: Plan, saved: dict, patient: str, claims: dict, backend=None) -> Result:
    """Run the plan. `backend.answer_topic(concept, allergy=False, window=None)` gives {'rows', 'records', 'lines'}; without it
    the steps that need the conflict check are skipped and the log says so."""
    res = Result()
    mine = {r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] not in ("lab",)}
    say = res.trace.append

    if plan.kind == "anchored":
        s = plan.slots
        if s["anchor_kind"] == "letter":
            letters = {r["file"]: r for r in saved["ledger"] if r["patient"] == patient and r.get("date") and claims.get(r["id"], {}).get("doc_type") == s["anchor"]}
            anchor_rows = list(letters.values())
        else:
            anchor_rows = _own_present(pipeline.topic_claims(saved, patient, s["anchor"]))
        if not anchor_rows and s["anchor_kind"] == "letter":
            say(f"STEP 1  ANCHOR  the patient has no dated {s['anchor']} letter")
            res.lines = [f"CANNOT ANSWER: {patient} has no dated {s['anchor'].replace('_', ' ')} letter to anchor the question on."]
            return res
        if not anchor_rows:
            seen = pipeline.topic_claims(saved, patient, s["anchor"])
            what = "; ".join(f"{r['status']}/{r['subject']} on {r['date']}" for r in seen) or "no claim at all"
            say(f"STEP 1  ANCHOR  no letter records {s['anchor']} as present for the patient (claims found: {what})")
            res.lines = [f"CANNOT ANSWER: no letter records {s['anchor']} as present for the patient, so there is no date to anchor the question on. "
                         f"What the letters do say: {what}."]
            return res
        pick = min if s["which"] == "first" else max
        row = pick(anchor_rows, key=lambda r: (r["date"], r["file"]))
        say(f"STEP 1  ANCHOR  {s['which']} letter that {'records ' if s['anchor_kind'] == 'concept' else 'is a '}{s['anchor']}: {row['file']} ({row['date']}); {len(anchor_rows)} claim(s) in all")
        window = window_for(s["relation"], row["date"])
        say(f"STEP 2  WINDOW  '{s['relation']}' {row['date']} -> {window}")
        rows = _rows_of_target(saved, patient, s["target"], mine)
        kept, undated = pipeline.apply_time(rows, window)
        say(f"STEP 3  TARGET  {s['target'][1]}: {len(rows)} claim(s), {len(kept)} inside the window" + (f", {undated} undated dropped" if undated else ""))
        res.data = {"anchor_date": row["date"], "window": window, "kept": kept}
        if not kept:
            dates = sorted({r["date"] for r in rows if r.get("date")})
            res.lines = [f"Nothing about {s['target'][1]} falls {s['relation']} {row['date']} ({s['anchor']}, {row['file']}); "
                         f"letters without a date cannot be placed in time. {s['target'][1]} appears in letters dated: {', '.join(dates) or 'none'}."]
            return res
        relation_text = ("State of the record as of that date (the newest letter on or before it)" if s["relation"] in ("when", "at the time", "at the time of", "once")
                         else f"Claims {s['relation']} that date")
        res.lines = [f"Anchor: {s['anchor']} is {s['which']} " + (f"recorded in {row['file']} on {row['date']}" if s["anchor_kind"] == "concept" else f"letter {row['file']} ({row['date']})") + f". {relation_text}:"]
        if len(kept) > 12:                     # a long list: one line per topic
            by_concept = {}
            for r in kept:
                by_concept.setdefault(r["concept"], []).append(r)
            res.lines.append(f"  {len(kept)} claims about {len(by_concept)} topics; one line per topic (topic: statuses, number of claims, dates):")
            for concept, group in sorted(by_concept.items()):
                dates = sorted({r["date"] for r in group})
                res.lines.append(f"  {concept}: {'/'.join(sorted({r['status'] for r in group}))}, {len(group)} claim(s), {dates[0]}" + (f" to {dates[-1]}" if len(dates) > 1 else ""))
        else:
            for r in sorted(kept, key=lambda r: (r["date"], r["concept"], r["file"])):
                res.lines.append("  " + _describe(r, claims))
        if backend and window.get("pick") is None:
            changed = []
            for concept in sorted({r["concept"] for r in kept}):
                done = backend.answer_topic(concept, window=window)
                differing = [x for x in done["records"] if x["check"]["verdict"] == "verified" and x["answer"] in ("different dose or use", "real conflict")]
                say(f"STEP 4  CHECK   {concept}: {len(done['records'])} pair(s), {len(differing)} verified difference(s)")
                if differing:
                    changed.append((concept, differing))
            res.lines.append("Dose, use or conflict between letters in this window: " + ("; ".join(f"{c} ({', '.join(sorted({x['answer'] for x in d}))})" for c, d in changed) if changed else "none verified."))
            res.data["changed"] = [c for c, _ in changed]
        return res

    if plan.kind == "class":
        members = [c for c in concepts.DRUG_CLASSES[plan.slots["class"]][1] if any(r["concept"] == c and r["patient"] == patient and r["topic"] == "medicine" for r in saved["ledger"])]
        say(f"STEP 1  MEMBERS {plan.slots['class']}: {', '.join(members) or 'none'} in the patient's letters")
        res.data = {"members": members}
        if not members:
            res.lines = [f"No {plan.slots['class']} in {patient}'s letters."]
            return res
        if backend is None:
            res.lines = ["The conflict check needs the models; not run."]
            return res
        problems, quiet = [], []
        for concept in members:
            done = backend.answer_topic(concept)
            verified = [x for x in done["records"] if x["check"]["verdict"] == "verified"]
            bad = [x for x in verified if x["answer"] in ("different dose or use", "real conflict")]
            say(f"STEP 2  CHECK   {concept}: {len(done['records'])} pair(s), {len(bad)} verified difference(s), {len(done['records']) - len(verified)} sent to a human")
            (problems if bad else quiet).append((concept, bad))
        res.data = {"members": members, "different": [c for c, _ in problems]}
        if problems:
            res.lines = [f"NOT CONSISTENT for {len(problems)} of {len(members)} drug(s):"]
            for concept, bad in problems:
                for x in bad[:2]:
                    a, b = x["pair"]["a"], x["pair"]["b"]
                    res.lines.append(f"  {concept}: {x['answer']}: {a['text']!r} ({a['date']}) vs {b['text']!r} ({b['date']})")
        else:
            res.lines = [f"CONSISTENT: no verified difference between letters for any of the {len(members)} drug(s): {', '.join(members)}."]
        return res

    if plan.kind == "relative":
        topic, words = plan.slots["topic"], plan.slots["words"]
        topic_rows = pipeline.topic_claims(saved, patient, topic)
        own = [r for r in topic_rows if r["subject"] == "patient"]
        rel = pipeline.filter_relatives(topic_rows, words, claims)
        say(f"STEP 1  OWN       {len(own)} claim(s) about the patient: {sorted({r['status'] for r in own}) or 'none'}")
        say(f"STEP 2  RELATIVE  {len(rel)} claim(s) about {', '.join(words) or 'a relative'}: {sorted({r['status'] for r in rel}) or 'none'}")
        own_yes = any(r["status"] == "present" for r in own)
        rel_yes = any(r["status"] == "present" for r in rel)
        verdict = ("Both the patient and the relative have it recorded as present." if own_yes and rel_yes else
                   "Only the relative has it recorded; the patient's own letters do not state it." if rel_yes else
                   "Only the patient has it recorded; no letter names a relative with it." if own_yes else
                   "Neither side has it recorded as present.")
        say(f"STEP 3  COMPARE   -> {verdict}")
        res.lines = [verdict]
        for label, group in (("patient", own), (", ".join(words) or "relative", rel)):
            for r in sorted(group, key=lambda r: (r["date"] or "", r["file"])):
                res.lines.append(f"  {label}: {_describe(r, claims)}")
        res.data = {"own": own_yes, "relative": rel_yes}
        return res

    # overview
    topics = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] in ("condition", "medicine")})
    say(f"STEP 1  TOPICS  {len(topics)} condition/medicine topics + the allergy group")
    if backend is None:
        res.lines = ["The conflict check needs the models; not run."]
        return res
    found, human = {}, 0
    for concept, allergy in [(t, False) for t in topics] + [(None, True)]:
        if not pipeline.select_pairs(saved, patient, concept, allergy):
            continue
        done = backend.answer_topic(concept, allergy=allergy)
        name = "allergy" if allergy else concept
        verified = [x for x in done["records"] if x["check"]["verdict"] == "verified"]
        human += len(done["records"]) - len(verified)
        real = [x for x in verified if x["answer"] == "real conflict"]
        say(f"STEP 2  CHECK   {name}: {len(done['records'])} pair(s), {len(real)} verified real conflict(s)")
        if real:
            found[name] = real
    res.data = {"conflict_topics": sorted(found), "sent_to_human": human}
    if not found:
        res.lines = [f"No verified real conflict in {patient}'s letters." + (f" ({human} pair answer(s) were sent to a human.)" if human else "")]
    else:
        res.lines = [f"VERIFIED CONFLICTS in {len(found)} topic(s): {', '.join(sorted(found))}."]
        for name, real in sorted(found.items()):
            x = real[0]
            a, b = x["pair"]["a"], x["pair"]["b"]
            res.lines.append(f"  {name}: {a['text']!r} ({a['file']}, {a['date']}) vs {b['text']!r} ({b['file']}, {b['date']})")
        if human:
            res.lines.append(f"{human} other pair answer(s) were sent to a human by the verifier.")
    return res
