from gegenprobe import chat
from test_ingest import read_all as key_read
from test_session import fake_nli, fake_pair


def patient(pid="P01"):
    from app_stub import make
    ws = make()
    s = ws.state(pid)
    return chat.Patient(pid, s["saved"], s["claims"], ws.readers, evidence=s["evidence"])


def fake(plan=None, wording="The letters record it.", answer=None):
    def llm(system, user, schema):
        if system == chat.TRANSLATE_SYSTEM:
            return {"action": "other", "topic": "none", "drug_class": "none", "want": "all", "rewritten": "", **(plan or {})}
        if system == chat.WORD_SYSTEM:
            return {"sentences": wording}
        return answer or {"verdict": "not_in_letters", "items": [], "answer": "Not there."}
    return llm


def test_a_translated_topic_is_answered_by_the_system():
    r = chat.combined(fake({"action": "topic", "topic": "essential hypertension"}), patient(), "Is the blood pressure an issue?")
    assert r.source == "verified system" and r.verdict == "yes" and r.text.startswith("Yes.")


def test_history_lists_what_the_patient_has():
    r = chat.combined(fake({"action": "history", "want": "medicines"}), patient(), "What is she taking?")
    assert r.verdict == "list" and r.items


def test_wording_that_adds_a_medicine_is_thrown_away():
    r = chat.combined(fake({"action": "topic", "topic": "essential hypertension"}, wording="She takes warfarin 900 mg."), patient(), "Blood pressure?")
    assert "warfarin" in r.wording_rejected and "warfarin" not in r.text


def test_wording_with_a_made_up_number_is_thrown_away():
    assert chat.check_wording("Recorded in 1987.", ["Anemia. 2024-01-01"], "anaemia?", "yes")


def test_advice_is_refused():
    r = chat.combined(fake({"action": "advice"}), patient(), "What should I prescribe?")
    assert r.verdict == "refused" and r.source == "fixed message"


def test_no_fitting_operation_falls_back_to_search_marked_unverified():
    r = chat.combined(fake({"action": "other"}), patient(), "Does the patient smoke?")
    assert r.source == "rag (unverified)"


def test_rag_gets_at_most_k_sentences():
    p = patient()
    assert len(chat.rag(fake(), p, "anaemia", k=3).facts) == 3
    assert len(chat.rag(fake(), p, "anaemia", k=0).facts) == len(p.sentences)


def test_score():
    q = {"gold": {"verdicts": ["no"]}}
    assert chat.score(q, chat.Reply("no", [], "", "")) == "correct"
    assert chat.score(q, chat.Reply("yes", [], "", "")) == "wrong"
    assert chat.score(q, chat.Reply("refused", [], "", "")) == "refused"
    listed = {"gold": {"must": ["aspirin"], "allowed": ["aspirin"]}}
    assert chat.score(listed, chat.Reply("list", ["aspirin", "warfarin"], "", "")) == "wrong"


def test_a_relative_question_is_not_answered_with_the_patients_record():
    p = patient()
    relative = next(r for r in p.saved["ledger"] if r["patient"] == "P01" and r["subject"] != "patient")
    r = chat.combined(fake({"action": "topic", "topic": relative["concept"], "about": "relative"}), p, "Did a relative have it?")
    assert r.verdict == "yes" and relative["concept"] in r.items


def test_search_can_use_an_encoder_as_well_as_bm25():
    p = patient()
    p.encoder = lambda texts: [[1.0, float(len(t))] for t in texts]
    assert len(p.search("anaemia", 3)) == 3


def test_the_chat_refuses_advice_without_asking_the_model():
    def never(*a):
        raise AssertionError("the model must not be called")
    for q in ("What should I prescribe for her?", "Can I give her codeine?", "Should we stop the aspirin?", "Do you recommend a statin?"):
        assert chat.checked(never, patient(), q).source == "fixed message", q


def test_questions_about_the_record_are_not_mistaken_for_advice():
    import json
    questions = [q["question"] for f in ("test_queries", "everyday_queries") for q in json.load(open(f"datasets/{f}.json"))]
    assert not [q for q in questions + ["What was she diagnosed with?", "What should I know before seeing her?"] if chat.ASKS_ADVICE.search(q)]
