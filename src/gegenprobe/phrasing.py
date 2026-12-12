"""Training sentences with many different wordings, so a model learns meaning and not six cue words.

The generated letters only ever say "No", "Denies", "NKDA", "Possible", "Query" and "Suspected".
Here every status, subject and time is written in many other ways. Each template has a hole {c}
for the condition. Wordings are kept apart from the hand-written hard set (see HARD_CUES), because
the hard set is the exam. A test checks that no template reuses a hard-set cue or frame.
"""
import random

# Cue phrases the hard set uses. Templates must not contain any of them.
HARD_CUES = [
    "cannot exclude", "not excluded", "likely", "questionable", "differential", "concern for",
    "awaiting results", "may have", "appears to", "cannot rule out", "suspicion of", "seems to",
    "not yet confirmed", "working diagnosis", "presumed", "to be confirmed", "under investigation",
    "excluded", "clear of", "free of", "absence of", "lacks", "none reported", "neither", "doesn't have",
    "hasn't had", "isn't present", "nothing to suggest", "not reported", "ruled out", "no sign of",
    "neg for", "negative findings", "pertinent negatives", "not present", "absent",
    "h/o", "hx of", "in 2019", "last winter", "as a child", "last week", "in march", "previously diagnosed",
    "prior ", "resolved", "ten years ago", "two years ago", "since childhood", "currently", "active ",
    "this week", "today", "since yesterday", "on admission", "persisting", "presently", "ongoing",
    "past medical history", "previous illnesses", "surgical history", "current problems",
    "mum", "paternal", "both parents", "uncles", "grandmother", "her mother", "father:", "fhx",
]

# (frame, status, time) for the patient. {c} is the condition.
PATIENT = [
    # suspected
    ("Consider {c}.", "suspected", "current"), ("{c} under consideration.", "suspected", "current"),
    ("Tests ordered to look for {c}.", "suspected", "current"), ("Raises the question of {c}.", "suspected", "current"),
    ("Cannot be certain about {c}.", "suspected", "current"), ("Is this {c}?", "suspected", "current"),
    ("Doubtful {c}.", "suspected", "current"), ("Findings hint at {c}.", "suspected", "current"),
    ("Signs point towards {c}, unproven.", "suspected", "current"),
    ("Clinician unsure whether {c} is present.", "suspected", "current"),
    ("Further tests needed for {c}.", "suspected", "current"), ("Thought to have {c}, not proven.", "suspected", "current"),
    ("Probable {c}.", "suspected", "current"), ("{c} is a possibility.", "suspected", "current"),
    ("Early signs of {c} noticed, to be checked.", "suspected", "current"),
    ("Doctor wonders about {c}.", "suspected", "current"),
    # denied
    ("{c} was not found.", "denied", "current"), ("Findings argue against {c}.", "denied", "current"),
    ("{c} not seen.", "denied", "current"), ("No evidence of {c}.", "denied", "current"),
    ("Reports no {c}.", "denied", "current"), ("{c} was looked for and not found.", "denied", "current"),
    ("Screened for {c}, nothing found.", "denied", "current"), ("Nil {c}.", "denied", "current"),
    ("Unremarkable for {c}.", "denied", "current"), ("Patient does not report {c}.", "denied", "current"),
    ("{c} did not occur.", "denied", "current"), ("Tests for {c} came back normal.", "denied", "current"),
    ("Does not suffer from {c}.", "denied", "current"), ("{c} is not a problem.", "denied", "current"),
    ("There is no {c}.", "denied", "current"), ("Examination shows no {c}.", "denied", "current"),
    # present
    ("Known {c}.", "present", "current"), ("Has {c}.", "present", "current"),
    ("Diagnosed with {c}.", "present", "current"), ("{c} confirmed on examination.", "present", "current"),
    ("Patient suffers from {c}.", "present", "current"), ("Documented {c}.", "present", "current"),
    ("Evidence of {c}.", "present", "current"), ("{c} noted.", "present", "current"),
    ("Positive for {c}.", "present", "current"), ("{c}, stable.", "present", "current"),
    ("Patient reports {c}.", "present", "current"), ("Complains of {c}.", "present", "current"),
    ("{c} at this appointment.", "present", "current"), ("{c} this morning.", "present", "current"),
    ("{c} at present.", "present", "current"), ("Examination shows {c}.", "present", "current"),
    # present, with a negation word that belongs to the description, not to the claim
    ("{c} not eased by painkillers.", "present", "current"), ("{c} that has not settled.", "present", "current"),
    ("{c}, no better after a week.", "present", "current"), ("{c} with no obvious cause.", "present", "current"),
    ("{c} not yet under control.", "present", "current"), ("{c} not linked to exertion.", "present", "current"),
    ("{c}, not improving.", "present", "current"), ("{c} with no relief from sleep.", "present", "current"),
    ("{c} but no fever.", "present", "current"), ("{c} despite no change in diet.", "present", "current"),
    # past, present then
    ("Remote history of {c}.", "present", "past"), ("{c} some years back.", "present", "past"),
    ("{c} at age 12.", "present", "past"), ("Episode of {c} long ago.", "present", "past"),
    ("Earlier bout of {c}.", "present", "past"), ("Old {c}.", "present", "past"),
    ("Recovered from {c} years ago.", "present", "past"), ("{c} in the past.", "present", "past"),
    ("Had {c} before moving here.", "present", "past"), ("Treated for {c} long ago.", "present", "past"),
    ("Formerly had {c}.", "present", "past"), ("{c} during youth.", "present", "past"),
    # past, denied then
    ("Has never experienced {c}.", "denied", "past"), ("No earlier episodes of {c}.", "denied", "past"),
    ("No record of {c} at any time.", "denied", "past"), ("Never suffered from {c}.", "denied", "past"),
]

# Two claims in one sentence: (frame, status of {a}, status of {b}). Each gives two rows, one per target.
COMPOUND = [
    ("{a} was not found, although {b} was.", "denied", "present"),
    ("{a} noted, but {b} not seen.", "present", "denied"),
    ("Consider {a}, while {b} was not found.", "suspected", "denied"),
    ("{a} is a possibility; {b} is established.", "suspected", "present"),
    ("Has {a} and probable {b}.", "present", "suspected"),
    ("{a} and {b} were not found.", "denied", "denied"),
    ("Known {a}; {b} still to be tested for.", "present", "suspected"),
    ("{a} is present, whereas {b} is not.", "present", "denied"),
    ("{a} confirmed while {b} remains unproven.", "present", "suspected"),
    ("{a} and {b} were both looked for, and only {a} was found.", "present", "denied"),
    ("Unsure about {a}, yet {b} is clear cut.", "suspected", "present"),
    ("{a} was not seen and {b} was only suspected.", "denied", "suspected"),
    ("Patient mentions {a} but has no {b}.", "present", "denied"),
    ("{a} is established; {b} is doubtful.", "present", "suspected"),
    ("Besides {a}, there is some doubt about {b}.", "present", "suspected"),
    ("{a} was documented and {b} was searched for in vain.", "present", "denied"),
    ("There is no {a}, nor any {b}.", "denied", "denied"),
    ("{a} and {b} are both established.", "present", "present"),
    ("Maybe {a}, maybe {b}.", "suspected", "suspected"),
    ("While {a} is doubtful, {b} is not in doubt.", "suspected", "present"),
    ("{a} yes, {b} no.", "present", "denied"),
]

RELATIVES = ["aunt", "cousin", "grandfather", "sister", "brother", "son", "daughter"]
# (frame, status, time) for a relative. {r} is the relative.
RELATIVE = [
    ("{r} has {c}.", "present", "current"), ("{r} lives with {c}.", "present", "current"),
    ("{r} was diagnosed with {c}.", "present", "past"), ("{r} died of {c}.", "present", "past"),
    ("{r} suffered {c} in later life.", "present", "past"), ("{r} developed {c} young.", "present", "past"),
    ("{r} was tested for {c} and it was not found.", "denied", "current"),
    ("{r} does not have {c}.", "denied", "current"), ("{r} never had {c}.", "denied", "past"),
    ("{r} may be developing {c}.", "suspected", "current"), ("{r} is thought to have {c}.", "suspected", "current"),
    ("{r} is being tested for {c}.", "suspected", "current"),
]

# Short lines whose meaning comes from the heading or the line above: (heading, lead, status, subject, time).
CONTEXT = [
    ("Possibilities", "", "suspected", "patient", "current"), ("Ideas to check", "", "suspected", "patient", "current"),
    ("Needs testing", "", "suspected", "patient", "current"), ("", "Might be:", "suspected", "patient", "current"),
    ("", "Looking for:", "suspected", "patient", "current"),
    ("Nothing found", "", "denied", "patient", "current"), ("", "Not found:", "denied", "patient", "current"),
    ("Does not have", "", "denied", "patient", "current"), ("", "Checked and normal:", "denied", "patient", "current"),
    ("Known conditions", "", "present", "patient", "current"), ("Diagnosed conditions", "", "present", "patient", "current"),
    ("", "Has the following:", "present", "patient", "current"),
    ("Earlier problems", "", "present", "patient", "past"), ("Old diagnoses", "", "present", "patient", "past"),
    ("Childhood illnesses", "", "present", "patient", "past"), ("", "Long ago:", "present", "patient", "past"),
    ("Maternal side", "", "present", "relative", "current"), ("Aunt", "", "present", "relative", "current"),
    ("Cousins", "", "present", "relative", "current"), ("", "In the family:", "present", "relative", "current"),
    ("Relatives who died", "", "present", "relative", "past"),
]

# Abbreviated writing. The conditions are abbreviations the hard set does not use.
ABBREV_CONCEPTS = ["AF", "COPD", "GERD", "UTI", "RA", "OA", "CHF", "TIA", "BPH", "URTI", "PE", "DVT"]
ABBREV = [
    ("Dx: {c}.", "present", "current"), ("Pt has {c}.", "present", "current"), ("Pt w/ {c}.", "present", "current"),
    ("{c} on ECG.", "present", "current"), ("Known {c}, on Rx.", "present", "current"),
    ("?{c}.", "suspected", "current"), ("Ddx: {c}.", "suspected", "current"), ("Prob {c}, awaiting labs.", "suspected", "current"),
    ("Neg {c}.", "denied", "current"), ("No {c} on ROS.", "denied", "current"), ("Pt w/o {c}.", "denied", "current"),
    ("{c}: neg.", "denied", "current"),
]

CONCEPTS = [
    "hypertension", "type 2 diabetes", "asthma", "anaemia", "migraine", "gout", "sleep apnea", "hypothyroidism",
    "osteoporosis", "heart failure", "kidney disease", "atrial fibrillation", "depression", "epilepsy",
    "pneumonia", "stroke", "heart attack", "breast cancer", "colon cancer", "high cholesterol",
    "chest pain", "shortness of breath", "headache", "palpitations", "dizziness", "nausea", "night sweats",
    "ankle swelling", "cough", "fever", "back pain", "arthritis", "eczema", "anxiety", "glaucoma",
    "liver disease", "ulcer", "tuberculosis", "fatigue", "vomiting",
]


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


def build_phrases(seed: int = 5, per_template: int = 4, compound_each: int = 6) -> list[dict]:
    """Labelled training sentences. Each template meets per_template different conditions."""
    rng = random.Random(seed)
    rows = []

    def add(text, heading, lead, status, subject, time, target, template=""):
        rows.append({"text": _cap(text), "heading": heading, "lead": lead, "target": target,
                     "status": status, "subject": subject, "time": time, "kind": "phrase", "template": template})

    for frame, status, time in PATIENT:
        for concept in rng.sample(CONCEPTS, per_template):
            add(frame.format(c=concept), "", "", status, "patient", time, concept, frame)
    for frame, status, time in RELATIVE:
        for concept in rng.sample(CONCEPTS, per_template):
            add(frame.format(c=concept, r=rng.choice(RELATIVES)), "", "", status, "relative", time, concept, frame)
    for heading, lead, status, subject, time in CONTEXT:
        for concept in rng.sample(CONCEPTS, per_template):
            add(f"{concept}.", heading, lead, status, subject, time, concept, f"{heading}|{lead}")
    for frame, first, second in COMPOUND:
        for _ in range(compound_each):
            a, b = rng.sample(CONCEPTS, 2)
            text = frame.format(a=a, b=b)
            add(text, "", "", first, "patient", "current", a, frame)
            add(text, "", "", second, "patient", "current", b, frame)
    for frame, status, time in ABBREV:
        for concept in rng.sample(ABBREV_CONCEPTS, per_template):
            add(frame.format(c=concept), "", "", status, "patient", time, concept, frame)
    seen, unique = set(), []
    for row in rows:
        key = (row["text"].lower(), row["heading"], row["lead"], row["target"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def split_by_template(rows: list[dict], fraction: float = 0.2, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Keep whole templates apart: (train rows, held-out rows). A held-out template is never trained on,
    so a model that does well on it has learned the meaning, not memorised that wording."""
    templates = sorted({r["template"] for r in rows})
    random.Random(seed).shuffle(templates)
    held = set(templates[:max(1, round(len(templates) * fraction))])
    return [r for r in rows if r["template"] not in held], [r for r in rows if r["template"] in held]
