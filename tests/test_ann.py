import numpy as np

from gegenprobe.ann import LSHIndex, hit_probability
from gegenprobe.dense import DenseIndex


def _vectors(n=300, dim=32, seed=1):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def test_finds_a_stored_vector_as_its_own_nearest():
    vectors = _vectors()
    index = LSHIndex(32, bits=8, tables=6)
    index.add(list(range(300)), vectors)
    assert all(index.search(vectors[i], 1)[0][0] == i for i in range(0, 300, 25))


def test_matches_exact_search_for_a_slightly_changed_query():
    vectors = _vectors()
    exact, lsh = DenseIndex(), LSHIndex(32, bits=6, tables=12)
    exact.add(list(range(300)), vectors)
    lsh.add(list(range(300)), vectors)
    noise = np.random.default_rng(2).standard_normal(32).astype(np.float32) * 0.05
    query = vectors[7] + noise
    assert lsh.search(query, 1)[0][0] == exact.search(query, 1)[0][0] == 7


def test_adding_in_two_steps_equals_adding_at_once():
    vectors = _vectors()
    once, twice = LSHIndex(32, seed=3), LSHIndex(32, seed=3)
    once.add(list(range(300)), vectors)
    twice.add(list(range(100)), vectors[:100])
    twice.add(list(range(100, 300)), vectors[100:])
    for i in range(0, 300, 30):
        assert once.search(vectors[i], 5) == twice.search(vectors[i], 5)


def test_empty_index_and_unseen_bucket():
    index = LSHIndex(8)
    assert index.search(np.ones(8), 3) == []
    index.add([5], np.ones((1, 8)))
    assert index.search(-np.ones(8), 3) == []          # opposite vector shares no bucket


def test_fewer_candidates_than_everything():
    vectors = _vectors(1000)
    index = LSHIndex(32, bits=10, tables=4)
    index.add(list(range(1000)), vectors)
    index.search(vectors[0], 5)
    assert 1 <= index.last_candidates < 1000


def test_hit_probability_formula():
    assert hit_probability(1.0, 12, 8) == 1.0
    assert abs(hit_probability(0.0, 1, 1) - 0.5) < 1e-9           # orthogonal: one coin flip
    assert hit_probability(0.9, 12, 8) > hit_probability(0.5, 12, 8)
    assert hit_probability(0.9, 12, 16) > hit_probability(0.9, 12, 8)

