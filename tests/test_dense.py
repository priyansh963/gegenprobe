import numpy as np

from gegenprobe import dense


def test_closest_direction_wins_regardless_of_vector_length():
    index = dense.DenseIndex()
    index.add([10, 20, 30], [[1, 0], [0, 1], [10, 1]])       # 30 points almost the same way as 10
    found = index.search([5, 0], k=3)
    assert [pid for pid, _ in found] == [10, 30, 20]
    assert np.isclose(found[0][1], 1.0)


def test_passages_added_later_are_found_without_rebuilding():
    index = dense.DenseIndex()
    assert index.search([1, 0]) == []
    index.add([1], [[0, 1]])
    index.add([2], [[1, 0]])
    assert index.search([1, 0], k=1)[0][0] == 2


def test_ties_keep_insertion_order_and_k_limits_the_list():
    index = dense.DenseIndex()
    index.add([5, 6, 7], [[1, 0], [1, 0], [1, 0]])
    assert [pid for pid, _ in index.search([1, 0], k=2)] == [5, 6]


def test_a_zero_vector_does_not_crash():
    index = dense.DenseIndex()
    index.add([1, 2], [[0, 0], [1, 0]])
    assert index.search([1, 0], k=1)[0][0] == 2


def test_cache_reuses_saved_vectors_and_recomputes_when_text_or_model_changes(tmp_path):
    calls = []

    def compute(texts):
        calls.append(len(texts))
        return [[float(len(t)), 1.0] for t in texts]

    first = dense.cached(tmp_path, "model-a", ["aa", "b"], compute)
    again = dense.cached(tmp_path, "model-a", ["aa", "b"], compute)
    assert calls == [2] and np.array_equal(first, again)
    dense.cached(tmp_path, "model-b", ["aa", "b"], compute)
    dense.cached(tmp_path, "model-a", ["aa", "c"], compute)
    assert calls == [2, 2, 2]


def test_each_text_is_encoded_once_even_when_the_list_grows(tmp_path):
    calls = []

    def compute(texts):
        calls.append(list(texts))
        return [[float(len(t)), 0.0] for t in texts]

    first = dense.cached_each(tmp_path, "m", ["aa", "b"], compute)
    second = dense.cached_each(tmp_path, "m", ["b", "ccc", "aa"], compute)
    assert calls == [["aa", "b"], ["ccc"]]
    assert second.tolist() == [[1.0, 0.0], [3.0, 0.0], [2.0, 0.0]] and first.shape == (2, 2)
