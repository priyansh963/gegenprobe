from gegenprobe import status_models as sm


def test_model_text_puts_target_first_and_context_before_sentence():
    e = {"text": "Chest pain.", "heading": "Excluded", "lead": "Checked:", "target": "chest pain"}
    assert sm.model_text(e) == ("chest pain", "Checked: Excluded | Chest pain.")
    assert sm.model_text({"text": "Gout."}) == ("", "Gout.")


def test_ready_made_input_marks_the_target_or_the_whole_sentence():
    marked = sm.ready_made_input({"text": "Denies chest pain but reports palpitations.", "target": "palpitations"})
    assert marked == "Denies chest pain but reports [entity] palpitations [entity]."
    whole = sm.ready_made_input({"text": "Low haemoglobin.", "target": ""})
    assert whole == "[entity] Low haemoglobin [entity]."
    with_context = sm.ready_made_input({"text": "Chest pain.", "target": "chest pain", "heading": "Excluded", "lead": ""})
    assert with_context == "Excluded: [entity] Chest pain [entity]."


def test_ready_made_labels_map_to_ours():
    assert sm.READY_LABELS == {"PRESENT": "present", "ABSENT": "denied", "POSSIBLE": "suspected"}
    assert set(sm.READY_LABELS.values()) == set(sm.TASKS["status"])


def test_rules_predict_all_three_tasks():
    out = sm.predict_rules([{"text": "No history of stroke.", "heading": "", "lead": ""}])
    assert out == {"status": ["denied"], "subject": ["patient"], "time": ["past"]}
