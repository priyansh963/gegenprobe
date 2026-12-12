from gegenprobe import queries

POOL = [
    {"pid": 0, "patient": "P1", "file": "a.txt", "heading": "Allergies", "text": "Aspirin. Codeine."},
    {"pid": 1, "patient": "P1", "file": "a.txt", "heading": "Family history", "text": "Father had heart attack."},
    {"pid": 2, "patient": "P1", "file": "a.txt", "heading": "Diagnoses", "text": "Heart attack. Gout."},
    {"pid": 3, "patient": "P2", "file": "a.txt", "heading": "Diagnoses", "text": "Gout."},
]
STATEMENTS = [
    {"patient": "P1", "file": "a.txt", "kind": "allergy", "concept": "aspirin", "text": "aspirin."},
    {"patient": "P1", "file": "a.txt", "kind": "family", "concept": "heart attack", "text": "father had heart attack."},
    {"patient": "P1", "file": "a.txt", "kind": "condition", "concept": "heart attack", "text": "heart attack."},
    {"patient": "P1", "file": "a.txt", "kind": "condition", "concept": "gout", "text": "gout."},
    {"patient": "P2", "file": "a.txt", "kind": "condition", "concept": "gout", "text": "gout."},
]


def test_a_statement_must_be_a_whole_sentence_not_the_end_of_a_longer_one():
    assert queries._mentions("father had heart attack.", "father had heart attack.")
    assert queries._mentions("heart attack. gout.", "gout.")
    assert not queries._mentions("father had heart attack.", "heart attack.")


def test_correct_passages_match_kind_concept_and_the_statement_s_own_document():
    assert queries._correct(POOL, STATEMENTS, "condition", ["heart attack"]) == {2}
    assert queries._correct(POOL, STATEMENTS, "family", ["heart attack"]) == {1}
    assert queries._correct(POOL, STATEMENTS, "condition", ["gout"]) == {2, 3}


def test_every_built_query_has_at_least_one_correct_passage():
    built = queries.build_queries(POOL, STATEMENTS)
    assert built and all(q["relevant"] for q in built)
    assert {"allergic to aspirin", "family history of heart attack", "gout"} <= {q["text"] for q in built}
