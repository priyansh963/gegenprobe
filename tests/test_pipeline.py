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


def test_parse_time_windows():
    p = pipeline.parse_time
    assert p("hemoglobin before 2024") == {"to": "2023-12-31"}
    assert p("allergies recorded after March 2025") == {"from": "2025-04-01"}
    assert p("between 2023 and 2025") == {"from": "2023-01-01", "to": "2025-12-31"}
    assert p("blood pressure in November 2023") == {"from": "2023-11-01", "to": "2023-11-30"}
    assert p("status as of January 2026") == {"to": "2026-01-31"}
    assert p("medications in the 2023 clinic note") == {"from": "2023-01-01", "to": "2023-12-31"}
    assert p("latest blood pressure reading") == {"pick": "newest"}
    assert p("earliest mention of hypertension") == {"pick": "oldest"}
    assert p("since the last referral") is None and p("no time here") is None


def test_apply_time_and_pairs():
    rows = [row("1", "present", "patient", "2022-01-01"), row("2", "present", "patient", "2024-05-01", "g"), row("3", "present", "patient", None, "h")]
    kept, undated = pipeline.apply_time(rows, {"to": "2023-12-31"})
    assert [r["id"] for r in kept] == ["1"] and undated == 1
    newest, _ = pipeline.apply_time(rows, {"pick": "newest"})
    assert [r["id"] for r in newest] == ["2"]
    pair = {"a": {"date": "2022-01-01"}, "b": {"date": "2024-05-01"}}
    assert not pipeline.pair_in_window(pair, {"to": "2023-12-31"}, {"2022-01-01"})
    assert pipeline.pair_in_window(pair, {"pick": "newest"}, {"2024-05-01"})


def test_relatives():
    assert pipeline.relative_words("does the brother have high blood pressure") == ["brother"]
    assert pipeline.relative_words("what illnesses run in the family") == []
    assert pipeline.relative_words("hello") is None
    rows = [row("1", "present", "relative", "2023-01-01"), row("2", "present", "patient", "2023-01-01", "g"), row("3", "present", "relative", "2023-01-01", "h")]
    rows[0]["text"], rows[2]["text"] = "High blood pressure.", "High blood pressure."
    claims = {"1": {"heading": "Brother", "lead": "Family history:"}, "3": {"heading": "Father", "lead": "Family history:"}}
    assert [r["id"] for r in pipeline.filter_relatives(rows, ["brother"], claims)] == ["1"]
    assert [r["id"] for r in pipeline.filter_relatives(rows, [], claims)] == ["1", "3"]


def test_retrieve_topic_votes_by_rank():
    rows = [{"concept": "a"}, {"concept": "b"}, {"concept": "b"}]
    best, hits = pipeline.retrieve_topic(rows, ["x", "y", "z"], "q", lambda q, t, k: [1, 0, 2][:k], k=3)
    assert best == "b" and len(hits) == 3
    assert pipeline.retrieve_topic(rows, ["x"], "q", lambda q, t, k: [], k=3) == (None, [])


def test_summary_does_not_say_no_conflict_when_a_verified_conflict_involves_the_claims():
    lines = pipeline.summarise([row("2", "present", "patient", "2026-05-11", "g")], [rec("real conflict", verifier.VERIFIED)])
    assert lines[0].startswith("YES:") and "on 2026-05-11" in lines[0] and "verified conflict" in lines[0] and "no conflict" not in lines[0]
    quiet = pipeline.summarise([row("2", "denied", "patient", "2026-05-11", "g")], [])
    assert quiet[0].startswith("NO, no conflict")


def test_second_opinion():
    near = [("sleep apnea", 0.7), ("asthma", 0.6), ("copd", 0.5)]
    assert pipeline.second_opinion("asthma", "sleep apnea", 0.80, 0.75, near)[0] == "sleep apnea"   # linker overrules
    assert pipeline.second_opinion("asthma", "sleep apnea", 0.60, 0.75, near)[0] == "asthma"        # guess in the top candidates
    assert pipeline.second_opinion("essential hypertension", "x", 0.40, 0.75, near)[0] is None      # not supported: refuse


def test_second_opinion_gap():
    near = [("anemia", 0.76), ("aspirin", 0.73), ("clopidogrel", 0.73)]
    assert pipeline.second_opinion("essential hypertension", "anemia", 0.76, 0.75, near, gap=0.03, margin=0.05)[0] is None   # near tie
    assert pipeline.second_opinion("essential hypertension", "anemia", 0.76, 0.75, near, gap=0.08, margin=0.05)[0] == "anemia"
    assert pipeline.second_opinion("aspirin", "anemia", 0.76, 0.75, near, gap=0.03, margin=0.05)[0] == "aspirin"            # both support it
