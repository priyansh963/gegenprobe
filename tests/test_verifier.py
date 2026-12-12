from gegenprobe import verifier

A = {"text": "Low haemoglobin.", "file": "d.pdf", "date": "2025-01-07", "origin": "official"}
B = {"text": "No history of low haemoglobin.", "file": "n.txt", "date": "2025-08-05", "origin": "member"}
EVIDENCE = {"text": {"d.pdf": "Discharge\nLow haemoglobin.\n", "n.txt": "Note\nNo history of low haemoglobin."},
            "meta": {"d.pdf": {"date": "2025-01-07", "origin": "official"}, "n.txt": {"date": "2025-08-05", "origin": "member"}}}
GOOD = {"pair": "real conflict", "nli": {"contradiction": .9, "entailment": .05, "neutral": .05}}


def answer(label="real conflict", **changes):
    return {"label": label, "a": {**A, **changes.get("a", {})}, "b": {**B, **changes.get("b", {})}}


def test_a_correct_answer_is_verified():
    assert verifier.verify(answer(), EVIDENCE, GOOD)["verdict"] == verifier.VERIFIED


def test_made_up_quote_is_caught():
    result = verifier.verify(answer(a={"text": "Severe anaemia."}), EVIDENCE, GOOD)
    assert result["verdict"] == verifier.ABSTAIN_EVIDENCE


def test_quote_from_the_wrong_letter_is_caught():
    assert verifier.verify(answer(a={"file": "n.txt"}), EVIDENCE, GOOD)["verdict"] == verifier.ABSTAIN_EVIDENCE


def test_wrong_date_and_wrong_order_are_caught():
    assert verifier.verify(answer(a={"date": "2025-02-02"}), EVIDENCE, GOOD)["verdict"] == verifier.ABSTAIN_EVIDENCE
    swapped = answer(a={"date": "2025-08-05"}, b={"date": "2025-01-07"})
    assert verifier.verify(swapped, EVIDENCE, GOOD)["verdict"] == verifier.ABSTAIN_EVIDENCE


def test_missing_date_needs_cannot_tell():
    undated = {"date": None}
    meta = {"d.pdf": {"date": None, "origin": "official"}, "n.txt": EVIDENCE["meta"]["n.txt"]}
    evidence = {"text": EVIDENCE["text"], "meta": meta}
    assert verifier.verify(answer(a=undated), evidence, GOOD)["verdict"] == verifier.ABSTAIN_EVIDENCE
    ok = verifier.verify(answer("cannot tell", a=undated), evidence, {**GOOD, "pair": "cannot tell"})
    assert ok["verdict"] == verifier.VERIFIED


def test_second_reader_disagreement_abstains():
    result = verifier.verify(answer(), EVIDENCE, {**GOOD, "pair": "no real difference"})
    assert result["verdict"] == verifier.ABSTAIN_READERS


def test_nli_veto_both_ways():
    contradiction = {"contradiction": .8, "entailment": .1, "neutral": .1}
    entailment = {"contradiction": .1, "entailment": .8, "neutral": .1}
    assert verifier.verify(answer("no real difference"), EVIDENCE, {"pair": "no real difference", "nli": contradiction})["verdict"] == verifier.ABSTAIN_READERS
    assert verifier.verify(answer("real conflict"), EVIDENCE, {"pair": "real conflict", "nli": entailment})["verdict"] == verifier.ABSTAIN_READERS


def test_no_letters_skips_letter_checks():
    assert verifier.verify(answer(), None, GOOD)["verdict"] == verifier.VERIFIED


def test_a_fragment_of_a_sentence_is_not_a_quote():
    # "T2DM." is the tail of "No history of T2DM.": same words, opposite meaning
    evidence = {"text": {"d.pdf": "No history of T2DM.\nSimvastatin 10 mg twice daily."}, "meta": {"d.pdf": {"date": "2025-01-07", "origin": "official"}}}
    assert verifier.quote_in_letter("No history of T2DM.", evidence["text"]["d.pdf"])
    assert not verifier.quote_in_letter("T2DM.", evidence["text"]["d.pdf"])
    assert not verifier.quote_in_letter("Simvastatin 10 mg", evidence["text"]["d.pdf"])
    assert verifier.quote_in_letter("Simvastatin 10 mg twice daily.", evidence["text"]["d.pdf"])


def test_heading_and_lead_must_match_the_store():
    from gegenprobe import verifier
    letter = "Brother:\nHigh blood pressure."
    ev = {"text": {"f.txt": letter}, "meta": {"f.txt": {"date": "2023-01-01", "origin": "member"}},
          "claims": {"s1": {"heading": "Brother", "lead": "Family history:"}}}
    def answer(heading, lead="Family history:"):
        c = {"id": "s1", "text": "High blood pressure.", "file": "f.txt", "date": "2023-01-01", "origin": "member", "heading": heading, "lead": lead}
        return {"label": "cannot tell", "a": c, "b": dict(c)}
    assert verifier.evidence_problems(answer("Brother"), ev) == []
    assert any("heading a" in p for p in verifier.evidence_problems(answer("Diagnoses"), ev))
    assert any("lead a" in p for p in verifier.evidence_problems(answer("Brother", ""), ev))
    del ev["claims"]
    assert verifier.evidence_problems(answer("Diagnoses"), ev) == []     # no stored claims given: nothing to compare with
