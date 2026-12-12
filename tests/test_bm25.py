import math

from gegenprobe import bm25


# Step 1: the tokenizer
def test_tokenize_lowercases_and_keeps_important_pieces():
    text = "No HbA1c of 6.5 % in T2DM, non-ST."
    assert bm25.tokenize(text) == ["no", "hba1c", "of", "6.5", "in", "t2dm", "non-st"]


# Later steps: the index and the score
def test_score_of_one_word_matches_the_formula():
    index = bm25.BM25()
    index.add(1, "alpha beta")
    [(pid, score)] = index.search("alpha")
    assert pid == 1
    assert math.isclose(score, math.log(4 / 3), rel_tol=1e-9)


def test_rare_word_outranks_common_word():
    index = bm25.BM25()
    index.add(1, "patient penicillin")
    index.add(2, "patient review")
    index.add(3, "patient plan")
    assert index.search("patient penicillin")[0][0] == 1


def test_only_the_best_k_are_returned():
    index = bm25.BM25()
    for pid in range(10):
        index.add(pid, "allergy")
    assert len(index.search("allergy", k=3)) == 3


def test_unknown_word_or_empty_index_gives_nothing():
    index = bm25.BM25()
    assert index.search("anything") == []
    index.add(1, "alpha")
    assert index.search("zebra") == []


def test_passage_added_after_a_search_is_found():
    index = bm25.BM25()
    index.add(1, "alpha")
    index.search("alpha")
    index.add(2, "gamma")
    assert index.search("gamma")[0][0] == 2
