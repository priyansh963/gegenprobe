from gegenprobe import claims, metrics


def test_a_decimal_point_does_not_split_a_sentence_but_a_full_stop_does():
    assert claims.split_sentences("Paracetamol 162.5 mg twice daily. Possible sleep apnea.") == [
        "Paracetamol 162.5 mg twice daily.", "Possible sleep apnea."]


def test_family_status_becomes_present_about_a_relative_and_denied_stays_denied():
    assert claims.labels_from_key({"status": "family", "subject": "father"}) == ("present", "relative")
    assert claims.labels_from_key({"status": "denied", "subject": "sister"}) == ("denied", "relative")
    assert claims.labels_from_key({"status": "suspected", "subject": "patient"}) == ("suspected", "patient")


def test_rules_read_cue_words_and_context_only_when_allowed():
    bare = {"text": "Stroke.", "heading": "On review", "lead": "Ruled out:"}
    assert claims.rule_status(bare, use_context=False) == "present"
    assert claims.rule_status(bare, use_context=True) == "denied"
    assert claims.rule_status({"text": "Denies nausea.", "heading": "", "lead": ""}, False) == "denied"
    assert claims.rule_status({"text": "Query sleep apnea.", "heading": "", "lead": ""}, False) == "suspected"
    relative = {"text": "Diabetes.", "heading": "Mother", "lead": "Family history:"}
    assert claims.rule_subject(relative, False) == "patient"
    assert claims.rule_subject(relative, True) == "relative"


def test_classification_report_counts_hits_and_misses():
    report = metrics.classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert report["accuracy"] == 0.75
    assert report["a"]["recall"] == 0.5 and report["a"]["precision"] == 1.0
    assert report["b"]["precision"] == 2 / 3 and report["b"]["recall"] == 1.0
