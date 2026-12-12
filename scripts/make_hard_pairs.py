"""Write datasets/hard_pairs.csv: 60 hand-written pairs of claims, 12 per answer.

The wordings are ones the training pairs never use (ruled out, free of, absence of, Mum, paternal, neg for ...).
Every row has Claude's label and an empty his_label column; where Priyansh fills his_label, that wins.
The labels follow the approved policy and only depend on language (negation, who the claim is about, the dose, a missing date),
not on medical knowledge, so they can be checked by reading. No pair uses 'suspected'.
Columns: id, label, date_a, origin_a, text_a, date_b, origin_b, text_b, his_label. The earlier letter is a; an undated letter is b.
"""
import csv

O, M = "official", "member"
RC, DC, DD, CT, ND = "real conflict", "different context", "different dose or use", "cannot tell", "no real difference"
ROWS = [
 # real conflict: same person, present against denied
 (RC, "2024-03-12", O, "Asthma is an established diagnosis.", "2025-06-02", M, "Asthma has been ruled out."),
 (RC, "2023-02-20", M, "Gout is a recognised problem.", "2024-08-09", O, "No sign of gout."),
 (RC, "2023-11-05", O, "Patient is free of migraine.", "2024-09-18", M, "Suffers from migraine."),
 (RC, "2022-07-14", M, "Absence of epilepsy documented.", "2025-01-30", O, "Epilepsy is an active diagnosis."),
 (RC, "2024-05-21", O, "Blood tests show anaemia.", "2025-02-11", M, "Neg for anaemia."),
 (RC, "2023-09-03", M, "Eczema excluded.", "2024-12-17", O, "Eczema is troubling the patient."),
 (RC, "2024-01-25", O, "Pneumonia on the chest film.", "2024-10-08", M, "Nothing to suggest pneumonia."),
 (RC, "2022-12-01", M, "Does not have glaucoma.", "2025-03-27", O, "Glaucoma is an established finding."),
 (RC, "2024-04-16", O, "Heart failure is not present.", "2025-05-05", M, "Heart failure is well documented."),
 (RC, "2023-06-19", M, "Penicillin allergy: rash.", "2025-04-02", O, "Patient lacks any drug allergy."),
 (RC, "2024-02-28", O, "Dizziness absent.", "2024-11-13", M, "Dizziness is a current complaint."),
 (RC, "2022-10-10", M, "Tuberculosis tests were all clear.", "2025-07-21", O, "Tuberculosis was found."),
 # different context: one claim is about the patient, the other about a relative
 (DC, "2024-01-10", O, "Mum has type 2 diabetes.", "2025-03-14", M, "Patient is free of type 2 diabetes."),
 (DC, "2023-05-22", M, "Paternal gout.", "2024-10-30", O, "Patient has no gout."),
 (DC, "2024-07-08", O, "Her uncles had stroke.", "2025-02-19", M, "Stroke excluded."),
 (DC, "2022-11-15", M, "Brother suffers from asthma.", "2024-06-12", O, "Asthma is on the problem list."),
 (DC, "2023-03-09", O, "Grandmother: breast cancer.", "2024-04-23", M, "No sign of breast cancer."),
 (DC, "2024-08-01", M, "Migraine is a regular trouble for the patient.", "2025-01-16", O, "Her sister is a migraine sufferer."),
 (DC, "2023-10-27", O, "Both parents had hypertension.", "2025-05-28", M, "Hypertension not present."),
 (DC, "2022-09-05", M, "Her cousin has been given a diagnosis of epilepsy.", "2024-03-06", O, "Epilepsy ruled out."),
 (DC, "2024-02-13", O, "Fhx: colon cancer.", "2025-08-12", M, "Colon cancer absent."),
 (DC, "2023-12-04", M, "Glaucoma is clearly present.", "2024-09-25", O, "Her mother has glaucoma."),
 (DC, "2024-06-17", O, "Her aunt's death was caused by a heart attack.", "2025-04-08", M, "Heart attack: none reported."),
 (DC, "2023-01-30", M, "Eczema flared up again.", "2024-07-15", O, "Her son has eczema."),
 # different dose or use: both present, the dose differs clearly
 (DD, "2023-04-11", O, "Metformin 500 mg once daily.", "2024-09-02", M, "Metformin 850 mg twice daily."),
 (DD, "2022-08-24", M, "Takes simvastatin 20 mg.", "2024-02-05", O, "Simvastatin 40 mg at night."),
 (DD, "2023-07-18", O, "Ramipril 5 mg daily.", "2025-01-09", M, "Ramipril increased to 10 mg daily."),
 (DD, "2024-03-30", M, "Amlodipine 5 mg.", "2025-06-24", O, "On amlodipine 10 mg."),
 (DD, "2022-12-12", O, "Atorvastatin 10 mg at bedtime.", "2024-05-14", M, "Atorvastatin 80 mg."),
 (DD, "2023-09-21", M, "Prescribed omeprazole 20 mg.", "2025-03-03", O, "Omeprazole 40 mg."),
 (DD, "2024-01-08", O, "Levothyroxine 50 mcg.", "2024-12-20", M, "Levothyroxine 100 mcg."),
 (DD, "2023-02-14", M, "Paracetamol 500 mg as needed.", "2024-08-26", O, "Paracetamol 1000 mg four times a day."),
 (DD, "2022-06-29", O, "Aspirin 75 mg.", "2023-11-17", M, "Aspirin 300 mg."),
 (DD, "2024-04-04", M, "Insulin 10 units before meals.", "2025-07-30", O, "Insulin 24 units."),
 (DD, "2023-08-08", O, "Sertraline 50 mg.", "2024-10-22", M, "Sertraline 100 mg."),
 (DD, "2024-05-06", M, "Warfarin 3 mg daily.", "2025-02-25", O, "Warfarin 5 mg daily."),
 # cannot tell: one letter has no date (the undated one is b)
 (CT, "2024-05-01", O, "Asthma is recorded in the notes.", "", M, "Asthma was ruled out."),
 (CT, "2023-10-13", M, "Metformin 500 mg.", "", O, "Metformin 1000 mg."),
 (CT, "2024-02-09", O, "Eczema is on record.", "", M, "Free of eczema."),
 (CT, "2022-12-18", M, "His brother is a gout sufferer.", "", M, "Gout absent."),
 (CT, "2024-06-27", O, "Simvastatin 10 mg.", "", M, "Simvastatin 40 mg."),
 (CT, "2023-04-05", M, "Epilepsy documented.", "", O, "Absence of epilepsy."),
 (CT, "2024-09-14", O, "Neg for pneumonia.", "", M, "Pneumonia on the chest film."),
 (CT, "2023-01-23", M, "Mum has migraine.", "", M, "Patient is free of migraine."),
 (CT, "2024-03-19", O, "Ramipril 2.5 mg daily.", "", M, "Ramipril 10 mg daily."),
 (CT, "2022-11-02", M, "Heart failure remains a diagnosis.", "", O, "Heart failure is not present."),
 (CT, "2024-07-22", O, "No sign of stroke.", "", M, "Stroke was found."),
 (CT, "2023-06-06", M, "Warfarin 5 mg daily.", "", O, "Warfarin 3 mg daily."),
 # no real difference: same status, same person, same dose, only the wording differs
 (ND, "2023-03-07", O, "Hypertension confirmed.", "2024-08-19", M, "Hypertension is well established."),
 (ND, "2024-01-15", M, "Asthma ruled out.", "2025-04-29", O, "Asthma is not part of the picture."),
 (ND, "2023-07-26", O, "Free of anaemia.", "2024-11-12", M, "Anaemia not present."),
 (ND, "2022-10-19", M, "Epilepsy documented.", "2025-02-06", O, "Patient has epilepsy."),
 (ND, "2024-04-23", O, "Migraine excluded.", "2025-05-14", M, "Absence of migraine."),
 (ND, "2023-05-30", M, "Gout is a problem for the patient.", "2024-12-03", O, "Gout is an ongoing issue."),
 (ND, "2024-02-05", O, "Mum has asthma.", "2025-01-21", M, "Mother has asthma."),
 (ND, "2023-09-12", M, "Pneumonia could not be demonstrated.", "2024-06-04", O, "No pneumonia was seen on the scan."),
 (ND, "2022-12-28", O, "Metformin 500 mg twice daily.", "2024-03-18", M, "On metformin 500 mg twice daily."),
 (ND, "2024-08-13", M, "Glaucoma screening was negative.", "2025-03-11", O, "Neg for glaucoma."),
 (ND, "2023-11-20", O, "Heart failure is present.", "2024-10-01", M, "Heart failure is clearly present."),
 (ND, "2024-05-28", M, "Her sister has eczema.", "2025-06-17", O, "Eczema affects her sister."),
]

with open("datasets/hard_pairs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "label", "date_a", "origin_a", "text_a", "date_b", "origin_b", "text_b", "his_label"])
    for i, (label, da, oa, ta, db, ob, tb) in enumerate(ROWS, 1):
        w.writerow([f"HP{i:03}", label, da, oa, ta, db, ob, tb, ""])
print(len(ROWS), "pairs written")
