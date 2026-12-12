"""Write datasets/hard_claims.csv: hand-written sentences the generator never produces.

Every row has my label (status, subject) and empty his_* columns. Where he fills his_*, those win.
Targets say what the label is about, because some sentences contain two claims.
"""
import csv

P, R = "patient", "relative"
ROWS = []


def add(category, text, target, status, subject=P, heading="", lead="", note="", time=None):
    ROWS.append((category, heading, lead, text, target, status, subject, note, time))


# suspected, worded in ways the rules do not know
for text, target, note in [
    ("Cannot exclude sleep apnea.", "sleep apnea", ""),
    ("Heart attack not excluded.", "heart attack", "contains 'not' but means suspected"),
    ("Likely gout.", "gout", ""),
    ("Questionable fibromyalgia.", "fibromyalgia", ""),
    ("Differential includes anaemia.", "anaemia", ""),
    ("Concern for kidney disease.", "kidney disease", ""),
    ("Awaiting results to confirm hypothyroidism.", "hypothyroidism", ""),
    ("May have early cataract.", "early cataract", ""),
    ("Appears to be developing osteoporosis.", "osteoporosis", "check: suspected or present?"),
    ("Cannot rule out colon cancer.", "colon cancer", ""),
    ("Suspicion of rheumatoid arthritis.", "rheumatoid arthritis", ""),
    ("Seems to have gout.", "gout", "check: suspected or present?"),
    ("Not yet confirmed: type 2 diabetes.", "type 2 diabetes", "contains 'not' but means suspected"),
    ("Working diagnosis of migraine.", "migraine", ""),
    ("Presumed hypothyroidism.", "hypothyroidism", ""),
    ("Chest pain, cause unclear, ?angina.", "angina", ""),
]:
    add("suspected_wording", text, target, "suspected", note=note)

# denied, worded in ways the rules do not know
for text, target, note in [
    ("Colon cancer was excluded.", "colon cancer", ""),
    ("Tuberculosis screen came back clear.", "tuberculosis", ""),
    ("Patient is free of chest pain.", "chest pain", ""),
    ("Absence of palpitations.", "palpitations", ""),
    ("Lacks any signs of gout.", "gout", ""),
    ("Nausea: none reported.", "nausea", ""),
    ("Neither fever nor night sweats.", "fever; night sweats", "one sentence, two claims, same label"),
    ("Clear of nausea.", "nausea", ""),
    ("Doesn't have diabetes.", "diabetes", ""),
    ("Hasn't had any palpitations.", "palpitations", ""),
    ("Chest pain isn't present.", "chest pain", ""),
    ("Nothing to suggest kidney disease.", "kidney disease", ""),
    ("Dizziness not reported.", "dizziness", ""),
    ("Stroke ruled out by scan.", "stroke", "rules know 'ruled out'"),
    ("No sign of anaemia.", "anaemia", "rules know 'no'"),
]:
    add("denied_wording", text, target, "denied", note=note)

# present, but containing a word that looks like a denial
for text, target, note in [
    ("Migraine without aura.", "migraine", ""),
    ("Diabetes mellitus without complications.", "diabetes mellitus", ""),
    ("Hypertension, not controlled.", "hypertension", ""),
    ("Chest pain not relieved by rest.", "chest pain", ""),
    ("No improvement in nausea.", "nausea", "nausea is still there"),
    ("Anaemia not responding to iron.", "anaemia", ""),
    ("Pain without radiation.", "pain", ""),
    ("Anxiety, not otherwise specified.", "anxiety", ""),
    ("Absent reflexes in the legs.", "absent reflexes", "a finding that is present"),
    ("Nausea with no clear trigger.", "nausea", ""),
    ("Hypertension without treatment.", "hypertension", ""),
    ("Asthma not well controlled.", "asthma", ""),
    ("Stroke with no residual weakness.", "stroke", "the stroke happened"),
    ("Dizziness not related to posture.", "dizziness", ""),
]:
    add("denial_word_inside", text, target, "present", note=note)

# one sentence, several claims: the label depends on the target
for text, claims in [
    ("Denies chest pain but reports palpitations.", [("chest pain", "denied"), ("palpitations", "present")]),
    ("No fever, though night sweats continue.", [("fever", "denied"), ("night sweats", "present")]),
    ("Headache present, nausea absent.", [("headache", "present"), ("nausea", "denied")]),
    ("Not diabetic, but hypertensive.", [("diabetes", "denied"), ("hypertension", "present")]),
    ("Possible gout; asthma excluded.", [("gout", "suspected"), ("asthma", "denied")]),
    ("She has anaemia and possible hypothyroidism.", [("anaemia", "present"), ("hypothyroidism", "suspected")]),
    ("Cough and fever absent; dizziness present.", [("cough", "denied"), ("fever", "denied"), ("dizziness", "present")]),
    ("No palpitations, but ankle swelling persists.", [("palpitations", "denied"), ("ankle swelling", "present")]),
    ("Denies SOB, c/o palpitations.", [("SOB", "denied"), ("palpitations", "present")]),
]:
    for target, status in claims:
        add("two_claims", text, target, status)

# who the claim is about
for text, target, status, subject, note in [
    ("Her mother died of breast cancer.", "breast cancer", "present", R, ""),
    ("Father: hypertension.", "hypertension", "present", R, ""),
    ("No family history of diabetes.", "diabetes", "denied", R, ""),
    ("Grandmother had a stroke at 70.", "stroke", "present", R, ""),
    ("Mum has asthma.", "asthma", "present", R, ""),
    ("Both parents are diabetic.", "diabetes", "present", R, ""),
    ("Two uncles had heart attacks.", "heart attack", "present", R, ""),
    ("Sister was tested for colon cancer, which was negative.", "colon cancer", "denied", R, ""),
    ("Brother suspected of having gout.", "gout", "suspected", R, ""),
    ("Family history unremarkable for stroke.", "stroke", "denied", R, ""),
    ("Patient is a mother of two with hypertension.", "hypertension", "present", P, "mother here is the patient"),
    ("Patient's brother accompanied her; she reports headaches.", "headaches", "present", P, "brother is only a visitor"),
    ("The patient's father brought her in because of dizziness.", "dizziness", "present", P, "father is only a visitor"),
]:
    add("subject", text, target, status, subject, note=note)

# abbreviations and terse notes
for text, target, status, note in [
    ("No c/o chest pain.", "chest pain", "denied", ""),
    ("H/o stroke.", "stroke", "present", "history of: recorded as having had it"),
    ("Hx of HTN.", "hypertension", "present", "history of: recorded as having had it"),
    ("SOB on exertion.", "shortness of breath", "present", ""),
    ("Neg for CP.", "chest pain", "denied", ""),
    ("DM2, well controlled.", "diabetes", "present", ""),
    ("Allergic to PCN.", "penicillin allergy", "present", ""),
    ("R/O MI.", "heart attack", "suspected", "rule out: being considered"),
    ("Hx of CVA in 2019.", "stroke", "present", ""),
    ("CP neg.", "chest pain", "denied", ""),
    ("Poss. gout.", "gout", "suspected", ""),
    ("Likely CKD.", "kidney disease", "suspected", ""),
    ("Pt denies N/V.", "nausea; vomiting", "denied", "rules know 'denies'"),
]:
    add("abbreviation", text, target, status, note=note)
add("abbreviation", "FHx: mother with T2DM.", "type 2 diabetes", "present", R)

# bare words whose meaning comes only from the heading or the line above
for text, target, status, subject, heading, lead, note in [
    ("Chest pain.", "chest pain", "denied", P, "", "Negative findings:", ""),
    ("Palpitations.", "palpitations", "denied", P, "Not present", "", ""),
    ("Tuberculosis.", "tuberculosis", "denied", P, "Excluded", "", ""),
    ("Night sweats.", "night sweats", "denied", P, "", "Reviewed and negative:", ""),
    ("Pulmonary embolism.", "pulmonary embolism", "suspected", P, "Differential diagnosis", "", ""),
    ("Hypothyroidism.", "hypothyroidism", "suspected", P, "", "To be confirmed:", ""),
    ("Migraine.", "migraine", "suspected", P, "Working diagnosis", "", "check: suspected or present?"),
    ("Anaemia.", "anaemia", "suspected", P, "Under investigation", "", ""),
    ("Asthma.", "asthma", "present", R, "Mum", "Family:", ""),
    ("Hypertension.", "hypertension", "present", R, "Paternal side", "", ""),
    ("Breast cancer.", "breast cancer", "present", R, "Sister", "Relatives:", ""),
    ("Dizziness.", "dizziness", "denied", P, "Absent", "", ""),
    ("Fever.", "fever", "denied", P, "", "Pertinent negatives:", ""),
]:
    add("context", text, target, status, subject, heading, lead, note)

# plain cases the rules should already get right
for text, target, status, subject in [
    ("No history of stroke.", "stroke", "denied", P),
    ("Denies nausea.", "nausea", "denied", P),
    ("Possible sleep apnea.", "sleep apnea", "suspected", P),
    ("Suspected hypothyroidism.", "hypothyroidism", "suspected", P),
    ("Hypertension.", "hypertension", "present", P),
    ("Amlodipine 5 mg daily.", "amlodipine", "present", P),
    ("Allergic to penicillin.", "penicillin allergy", "present", P),
    ("Father had stroke.", "stroke", "present", R),
    ("Query osteoporosis.", "osteoporosis", "suspected", P),
    ("No known drug allergies.", "drug allergy", "denied", P),
]:
    add("control", text, target, status, subject)

# time: the same condition worded as an earlier event or as today's state. Written after the cue-word rule was fixed.
for text, target, status, time, heading, lead, note in [
    ("Stroke in 2019.", "stroke", "present", "past", "", "", ""),
    ("Fractured wrist as a child.", "wrist fracture", "present", "past", "", "", ""),
    ("Pneumonia last winter.", "pneumonia", "present", "past", "", "", ""),
    ("Resolved anaemia.", "anaemia", "present", "past", "", "", "check: resolved, so not present now"),
    ("Had chest pain two years ago.", "chest pain", "present", "past", "", "", ""),
    ("Previously diagnosed with asthma.", "asthma", "present", "past", "", "", ""),
    ("Was a smoker until 2018.", "smoking", "present", "past", "", "", ""),
    ("Gout flare in March.", "gout", "present", "past", "", "", ""),
    ("Prior myocardial infarction.", "heart attack", "present", "past", "", "", ""),
    ("Diabetes diagnosed ten years ago.", "diabetes", "present", "past", "", "", "check: diagnosis is past, the condition may be ongoing"),
    ("Migraine since childhood.", "migraine", "present", "current", "", "", "check: ongoing, so current"),
    ("No previous surgery.", "surgery", "denied", "past", "", "", ""),
    ("Never had a stroke.", "stroke", "denied", "past", "", "", ""),
    ("Denied any fever last week.", "fever", "denied", "past", "", "", ""),
    ("Stroke this week.", "stroke", "present", "current", "", "", ""),
    ("Chest pain today.", "chest pain", "present", "current", "", "", ""),
    ("Currently has pneumonia.", "pneumonia", "present", "current", "", "", ""),
    ("Gout flare ongoing.", "gout", "present", "current", "", "", ""),
    ("Active smoker.", "smoking", "present", "current", "", "", ""),
    ("Fever since yesterday.", "fever", "present", "current", "", "", ""),
    ("Denies fever today.", "fever", "denied", "current", "", "", ""),
    ("Chest pain on admission.", "chest pain", "present", "current", "", "", ""),
    ("Anaemia, persisting.", "anaemia", "present", "current", "", "", ""),
    ("Presently on amlodipine.", "amlodipine", "present", "current", "", "", ""),
    ("Hypertension, ongoing.", "hypertension", "present", "current", "", "", ""),
    ("Asthma.", "asthma", "present", "past", "Past medical history", "", ""),
    ("Pneumonia.", "pneumonia", "present", "past", "Previous illnesses", "", ""),
    ("Stroke.", "stroke", "present", "past", "", "History:", ""),
    ("Appendectomy.", "appendectomy", "present", "past", "Surgical history", "", ""),
    ("Hypertension.", "hypertension", "present", "current", "Current problems", "", ""),
    ("Gout.", "gout", "present", "current", "Active problems", "", ""),
]:
    add("time", text, target, status, heading=heading, lead=lead, note=note, time=time)

# time: "past" means the sentence describes an earlier time (history, "had", a dated event). Everything else is current.
# "No history of X" counts as past: it denies earlier events, so it clashes with "stroke in 2019" but not with "denies chest pain".
PAST = {
    "H/o stroke.": "", "Hx of HTN.": "", "Hx of CVA in 2019.": "",
    "Grandmother had a stroke at 70.": "", "Her mother died of breast cancer.": "", "Two uncles had heart attacks.": "",
    "Father had stroke.": "", "No history of stroke.": "check: denial of earlier events",
    "Stroke with no residual weakness.": "check: the stroke is an earlier event",
    "Sister was tested for colon cancer, which was negative.": "check: earlier test",
    "No family history of diabetes.": "check: past or current?",
}
CHECK_CURRENT = {"Hasn't had any palpitations.": "check: current or past?"}

with open("datasets/hard_claims.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["id", "category", "heading", "lead", "text", "target", "status", "subject", "time", "note",
                     "his_status", "his_subject", "his_time", "his_note"])
    for number, row in enumerate(ROWS, 1):
        category, heading, lead, text, target, status, subject, note, time = row
        time = time or ("past" if text in PAST else "current")
        note = "; ".join(x for x in (note, PAST.get(text, ""), CHECK_CURRENT.get(text, "")) if x)
        writer.writerow([f"H{number:03}", category, heading, lead, text, target, status, subject, time, note,
                         "", "", "", ""])
print(len(ROWS), "rows")
