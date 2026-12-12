from gegenprobe import ledger as lg


def test_topic_comes_from_the_heading():
    assert lg.topic_of("Allergies", "medicine") == "allergy"
    assert lg.topic_of("Drug allergies", "medicine") == "allergy"
    assert lg.topic_of("Current medicines", "medicine") == "medicine"
    assert lg.topic_of("Drugs on admission", "medicine") == "medicine"
    assert lg.topic_of("Medical history", "condition") == "condition"      # 'medical' is not 'medicine'
    assert lg.topic_of("", "lab") == "lab"
    assert lg.topic_of("Assessment", "symptom") == "condition"


def test_extract_value_reads_dose_and_frequency():
    assert lg.extract_value("Paracetamol 162.5 mg twice daily.") == "162.5 mg twice daily"
    assert lg.extract_value("Amlodipine 2.5 mg.") == "2.5 mg"
    assert lg.extract_value("Gout.") == ""


def _claim(id, file, concept="gout", status="present", subject="patient", time="current", value="", topic="condition", date="2024-01-01"):
    return {"id": id, "patient": "P1", "file": file, "concept": concept, "topic": topic, "status": status,
            "subject": subject, "time": time, "value": value, "date": date, "origin": "member"}


def test_candidates_need_a_difference_and_different_letters():
    a, b, c = _claim("1", "a"), _claim("2", "b", status="denied"), _claim("3", "b")
    pairs = lg.candidate_pairs([a, b, c])
    assert [(p["first"], p["second"], p["differs"]) for p in pairs] == [("1", "2", ["status"])]   # 1-3 agree; 2-3 share a letter


def test_a_father_against_the_patient_is_a_candidate_about_who():
    pairs = lg.candidate_pairs([_claim("1", "a", subject="relative"), _claim("2", "b", status="denied")])
    assert pairs[0]["differs"] == ["status", "subject"]


def test_a_dose_change_is_a_candidate_about_value():
    pairs = lg.candidate_pairs([_claim("1", "a", "aspirin", value="75 mg", topic="medicine"),
                                _claim("2", "b", "aspirin", value="150 mg", topic="medicine")])
    assert pairs[0]["differs"] == ["value"]


def test_any_allergy_meets_the_no_allergies_claim():
    pairs = lg.candidate_pairs([_claim("1", "a", "aspirin", topic="allergy"),
                                _claim("2", "b", "drug allergy", status="denied", topic="allergy")])
    assert len(pairs) == 1 and pairs[0]["differs"] == ["status"]
    two_allergies = lg.candidate_pairs([_claim("1", "a", "aspirin", topic="allergy"), _claim("2", "b", "codeine", topic="allergy")])
    assert two_allergies == []


def test_earlier_letter_comes_first_and_missing_dates_are_flagged():
    pairs = lg.candidate_pairs([_claim("late", "a", date="2026-01-01"), _claim("early", "b", status="denied", date="2022-01-01")])
    assert (pairs[0]["first"], pairs[0]["second"], pairs[0]["undated"]) == ("early", "late", False)
    undated = lg.candidate_pairs([_claim("1", "a", date=None), _claim("2", "b", status="denied")])
    assert undated[0]["undated"] is True


def test_labs_are_not_compared():
    assert lg.candidate_pairs([_claim("1", "a", "hba1c", topic="lab", value="6.1"), _claim("2", "b", "hba1c", topic="lab", value="6.4")]) == []
