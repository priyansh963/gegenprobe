from gegenprobe import pipeline, verifier


def claim(i, text, date, file):
    return {"id": i, "file": file, "text": text, "heading": "Medical history", "lead": "", "date": date, "origin": "official",
            "status": "x", "subject": "x", "value": ""}


def make_pair():
    a = claim("P1-s1", "Has epilepsy.", "2022-01-01", "a.txt")
    b = claim("P1-s2", "No history of epilepsy.", "2023-01-01", "b.txt")
    return {"id": "P1-s1|P1-s2", "patient": "P1", "concept": "epilepsy", "differs": ["status"], "a": a, "b": b}


def readers(status_b="denied", second="real conflict", nli=None):
    nli = nli or {"contradiction": .9, "entailment": .05, "neutral": .05}
    def read(items):
        return [("present", "patient"), (status_b, "patient")]
    return read, (lambda pairs: [second] * len(pairs)), (lambda pairs: [nli] * len(pairs))


def evidence():
    return {"text": {"a.txt": "Has epilepsy.", "b.txt": "No history of epilepsy."},
            "meta": {"a.txt": {"date": "2022-01-01", "origin": "official"}, "b.txt": {"date": "2023-01-01", "origin": "official"}}}


def test_conflict_is_answered_and_verified():
    [r] = pipeline.answer_pairs([make_pair()], *readers(), evidence())
    assert r["answer"] == "real conflict" and r["check"]["verdict"] == verifier.VERIFIED


def test_second_reader_disagreement_abstains():
    [r] = pipeline.answer_pairs([make_pair()], *readers(second="no real difference"), evidence())
    assert r["check"]["verdict"] == verifier.ABSTAIN_READERS


def test_bad_quote_abstains_on_evidence():
    ev = evidence(); ev["text"]["b.txt"] = "Something else."
    [r] = pipeline.answer_pairs([make_pair()], *readers(), ev)
    assert r["check"]["verdict"] == verifier.ABSTAIN_EVIDENCE


def test_no_pairs():
    assert pipeline.answer_pairs([], *readers(), None) == []


def test_select_pairs_by_concept_and_allergy():
    saved = {"ledger": [{"id": "1", "topic": "condition"}, {"id": "2", "topic": "condition"}, {"id": "3", "topic": "allergy"}, {"id": "4", "topic": "allergy"}],
             "pairs": [{"patient": "P1", "concept": "epilepsy", "first": "1", "second": "2"},
                       {"patient": "P1", "concept": "aspirin", "first": "3", "second": "4"},
                       {"patient": "P2", "concept": "epilepsy", "first": "1", "second": "2"}]}
    assert len(pipeline.select_pairs(saved, "P1", "epilepsy")) == 1
    assert len(pipeline.select_pairs(saved, "P1", None, allergy=True)) == 1
    assert pipeline.select_pairs(saved, "P1", None) == []


def row(i, status, subject, date, file="f"):
    return {"id": i, "patient": "P1", "concept": "x", "topic": "condition", "status": status, "subject": subject, "date": date, "origin": "member", "file": file}


def rec(answer, verdict):
    return {"answer": answer, "check": {"verdict": verdict}}


def test_summary_yes_no_conflict_and_relative():
    yes = pipeline.summarise([row("1", "present", "patient", "2022-01-01"), row("2", "present", "patient", "2024-01-01", "g"), row("3", "present", "relative", "2023-01-01", "h")], [])
    assert yes[0].startswith("YES, no conflict") and "2022-01-01 to 2024-01-01" in yes[0] and any("relative" in l for l in yes)
    conflict = pipeline.summarise([row("1", "present", "patient", "2022-01-01"), row("2", "denied", "patient", "2024-01-01", "g")],
                                  [rec("real conflict", verifier.VERIFIED)])
    assert conflict[0].startswith("CONFLICT") and "says denied" in conflict[0]
    unconfirmed = pipeline.summarise([row("1", "present", "patient", "2022-01-01"), row("2", "denied", "patient", "2024-01-01", "g")],
                                     [rec("real conflict", verifier.ABSTAIN_READERS)])
    assert any("unconfirmed" in l for l in unconfirmed) and any("sent to a human" in l for l in unconfirmed)
    assert pipeline.summarise([], []) == ["No letter mentions this topic."]


def test_context_names_the_brother():
    assert pipeline.context_of({"lead": "Family history:", "heading": "Brother"}) == "Family history > Brother"
    assert pipeline.context_of({"lead": "", "heading": ""}) == ""
