"""Write datasets/blind_claims.csv: a fresh set of sentences nobody tuned anything on.

The hard set guided our training templates, so it is no longer a blind test. This set is written
once, labelled before any model sees it, and scored ONCE at the very end:
    python scripts/compare_status.py blind --final
Columns match the hard set. Where he fills his_*, those win.
"""
import csv

P, R = "patient", "relative"
CURRENT, PAST = "current", "past"
ROWS = []


def add(category, text, target, status, subject=P, time=CURRENT, heading="", lead="", note=""):
    ROWS.append((category, heading, lead, text, target, status, subject, time, note))


# two claims in one sentence (one row per claim)
for text, claims_ in [
    ("Her ankles are swollen, but the heart tracing shows no arrhythmia.", [("ankle swelling", "present"), ("arrhythmia", "denied")]),
    ("He has long-standing asthma and possibly early emphysema.", [("asthma", "present"), ("emphysema", "suspected")]),
    ("Ultrasound showed a liver cyst and no kidney stones.", [("liver cyst", "present"), ("kidney stones", "denied")]),
    ("Likely vertigo, although the hearing loss is established.", [("vertigo", "suspected"), ("hearing loss", "present")]),
    ("Blood sugar is fine, so no diabetes, but cholesterol is high.", [("diabetes", "denied"), ("high cholesterol", "present")]),
]:
    for target, status in claims_:
        add("two_claims", text, target, status)

# doubt, worded in new ways
for text, target, note in [
    ("Gout would fit these symptoms, though nothing is proven.", "gout", ""),
    ("Too early to say whether this is pneumonia.", "pneumonia", ""),
    ("Shingles is possible but unconfirmed.", "shingles", ""),
    ("Is a bowel obstruction behind the vomiting?", "bowel obstruction", ""),
    ("Tests may show lupus.", "lupus", ""),
]:
    add("suspected_wording", text, target, "suspected", note=note)
add("suspected_wording", "The scan makes pneumonia unlikely.", "pneumonia", "denied", note="ASK: denied or suspected?")

# denial, worded in new ways
add("denied_wording", "No trace of infection in the urine.", "urinary infection", "denied")
add("denied_wording", "Neither wheeze nor cough was heard.", "wheeze", "denied")
add("denied_wording", "Neither wheeze nor cough was heard.", "cough", "denied")
add("denied_wording", "The patient is not anaemic.", "anaemia", "denied")
add("denied_wording", "Nothing abnormal to point to heart failure.", "heart failure", "denied")

# abbreviations
add("abbreviation", "Pt c/o SOB.", "shortness of breath", "present")
add("abbreviation", "No hx of MI.", "heart attack", "denied", time=PAST)
add("abbreviation", "HTN on meds.", "hypertension", "present")
add("abbreviation", "Pt afebrile.", "fever", "denied", note="ASK: counts as denied?")
add("abbreviation", "Rule out PE.", "pulmonary embolism", "suspected")

# bare word under a heading or line
add("context", "Pneumonia.", "pneumonia", "denied", heading="Ruled out")
add("context", "Anaemia.", "anaemia", "suspected", heading="Still waiting on tests")
add("context", "Gout.", "gout", "present", heading="Current illnesses")
add("context", "Breast cancer.", "breast cancer", "present", subject=R, lead="Mother:", note="ASK: current or past?")

# a negation word inside a present claim
add("denial_word_inside", "Cough that never goes away.", "cough", "present")
add("denial_word_inside", "Asthma that does not respond to inhalers.", "asthma", "present")
add("denial_word_inside", "Headache lasting several days without pause.", "headache", "present")
add("denial_word_inside", "Rash with no clear cause identified.", "rash", "present")

# whose, and when
add("subject", "His father died of a stroke.", "stroke", "present", subject=R, time=PAST)
add("subject", "Grandmother has dementia.", "dementia", "present", subject=R)
add("time", "Patient had chickenpox in childhood.", "chickenpox", "present", time=PAST, note="ASK: past or current?")
add("time", "Broke his arm two winters ago.", "arm fracture", "present", time=PAST)

# easy controls
add("control", "Patient has asthma.", "asthma", "present")
add("control", "No fever.", "fever", "denied")
add("control", "Possible migraine.", "migraine", "suspected")
add("control", "Type 2 diabetes confirmed.", "type 2 diabetes", "present")

# Labels he decided himself in a question round (12 Dec): (text, target) -> (status, subject, time)
DECIDED = {
    ("The scan makes pneumonia unlikely.", "pneumonia"): ("denied", P, CURRENT),
    ("Pt afebrile.", "fever"): ("denied", P, CURRENT),
    ("Breast cancer.", "breast cancer"): ("present", R, CURRENT),
    ("Patient had chickenpox in childhood.", "chickenpox"): ("present", P, PAST),
}

header = ["id", "category", "heading", "lead", "text", "target", "status", "subject", "time", "note",
          "his_status", "his_subject", "his_time", "his_note"]
with open("datasets/blind_claims.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(header)
    for number, (category, heading, lead, text, target, status, subject, time, note) in enumerate(ROWS, 1):
        his = DECIDED.get((text, target), ("", "", ""))
        writer.writerow([f"B{number:03}", category, heading, lead, text, target, status, subject, time, note.replace("ASK: ", "was a question: "),
                         *his, "decided by him" if his[0] else ""])
print(len(ROWS), "rows written to datasets/blind_claims.csv")
