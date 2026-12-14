from gegenprobe import checker, views


def row(concept, status="present", topic="medicine", subject="patient", value="", text=None):
    return {"id": f"{concept}-{status}", "patient": "P1", "concept": concept, "topic": topic, "status": status, "subject": subject,
            "value": value, "file": "a.txt", "date": "2024-01-01", "origin": "official", "text": text or concept}


SAVED = {"ledger": [row("aspirin", value="81 mg"), row("lisinopril"), row("anemia", topic="condition"),
                    row("anemia", "denied", topic="condition"), row("stroke", "denied", topic="condition")], "pairs": []}
SENTENCES = [{"text": "Aspirin 81 mg."}, {"text": "Lisinopril."}]


def run(question, verdict, items, text=""):
    return checker.check(SAVED, "P1", question, verdict, items, text, SENTENCES)


def test_a_right_list_passes():
    assert run("What is she taking?", "list", ["aspirin", "lisinopril"]).status == "agrees"


def test_an_unrecorded_medicine_is_flagged():
    assert any("warfarin" in p for p in run("What is she taking?", "list", ["aspirin", "lisinopril", "warfarin"]).problems)


def test_a_missing_medicine_is_flagged():
    assert any("lisinopril" in p for p in run("What is she taking?", "list", ["aspirin"]).problems)


def test_yes_for_a_ruled_out_condition_is_flagged():
    assert run("Has she had a stroke?", "yes", []).problems


def test_no_for_a_recorded_medicine_is_flagged():
    assert run("Is she on aspirin?", "no", []).problems


def test_a_made_up_dose_is_flagged():
    assert run("Is she on aspirin?", "yes", ["aspirin"], "Aspirin 500 mg.").problems


def test_a_conflict_in_the_letters_is_reported():
    got = run("Is she anaemic?", "yes", ["anemia"])
    assert got.conflicts and got.status == "warning" and not got.problems


def test_nothing_to_compare_is_not_called_agreement():
    assert run("Does she smoke?", "not_in_letters", []).status == "not_checked"


def test_the_retrieval_comparison_runs_all_four_methods():
    sentences = [{"text": t, "heading": "", "file": "a"} for t in ("Aspirin 81 mg.", "Anemia.", "No history of stroke.")]
    encode = lambda texts: [[1.0, len(t) / 10] for t in texts]
    assert len(views.compare_retrieval(sentences, "aspirin", encode, 2)) == 4
    assert list(views.compare_retrieval(sentences, "aspirin")) == ["Word search (BM25, from scratch)"]


def test_entities_and_relations_are_found():
    things, links = views.extract([{"text": "Aspirin 81 mg.", "heading": "", "lead": ""}])
    assert {t["type"] for t in things} >= {"DRUG", "DOSE"} and links[0]["relation"] == "has_dose"


def test_an_item_in_a_no_answer_is_not_a_claim_that_the_patient_has_it():
    assert not run("Has she had a stroke?", "no", ["stroke"]).problems
