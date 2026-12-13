from gegenprobe.doctype import DocumentTypeClassifier

TEXTS = ["Hospital discharge letter Diagnoses: hypertension Drugs on admission", "Hospital discharge letter Family history asthma",
         "Laboratory report Test BMI HbA1c LDL", "Laboratory report Test cholesterol", "Medicine list Current medicines Aspirin 81 mg",
         "Medicine list Current medicines Metformin"]
LABELS = ["discharge", "discharge", "lab_report", "lab_report", "medicine_list", "medicine_list"]


def test_learns_the_types_from_words():
    clf = DocumentTypeClassifier().fit(TEXTS, LABELS)
    assert clf.predict(["Laboratory report HbA1c", "Current medicines Aspirin", "Drugs on admission asthma"]) == ["lab_report", "medicine_list", "discharge"]


def test_probabilities_sum_to_one_and_unknown_words_do_not_crash():
    clf = DocumentTypeClassifier().fit(TEXTS, LABELS)
    p = clf.predict_proba("zzz qqq")
    assert abs(sum(p.values()) - 1) < 1e-9 and set(p) == set(LABELS)
