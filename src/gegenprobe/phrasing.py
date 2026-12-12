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


def build_phrases(seed: int = 5, per_template: int = 4) -> list[dict]:
    """Labelled training sentences. Each template meets per_template different conditions."""
    rng = random.Random(seed)
    rows = []

    def add(text, heading, lead, status, subject, time):
        rows.append({"text": _cap(text), "heading": heading, "lead": lead, "status": status,
                     "subject": subject, "time": time, "kind": "phrase"})

    for frame, status, time in PATIENT:
        for concept in rng.sample(CONCEPTS, per_template):
            add(frame.format(c=concept), "", "", status, "patient", time)
    for frame, status, time in RELATIVE:
        for concept in rng.sample(CONCEPTS, per_template):
            add(frame.format(c=concept, r=rng.choice(RELATIVES)), "", "", status, "relative", time)
    for heading, lead, status, subject, time in CONTEXT:
        for concept in rng.sample(CONCEPTS, per_template):
            add(f"{concept}.", heading, lead, status, subject, time)
    seen, unique = set(), []
    for row in rows:
        key = (row["text"].lower(), row["heading"], row["lead"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique
