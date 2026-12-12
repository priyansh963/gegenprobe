import math

from gegenprobe import metrics


def test_recall_counts_the_share_found_in_the_top_k():
    assert metrics.recall_at_k([5, 9, 1, 2], {1, 2, 3, 4}, k=3) == 0.25
    assert metrics.recall_at_k([5, 9], set(), k=3) == 0.0


def test_reciprocal_rank_is_one_over_the_first_hit():
    assert metrics.reciprocal_rank([7, 3, 8], {8}) == 1 / 3
    assert metrics.reciprocal_rank([7, 3, 8], {99}) == 0.0


def test_ndcg_is_one_when_all_correct_come_first_and_lower_otherwise():
    assert metrics.ndcg_at_k([1, 2, 9], {1, 2}, k=3) == 1.0
    worse = metrics.ndcg_at_k([9, 1, 2], {1, 2}, k=3)
    assert 0 < worse < 1
    assert math.isclose(worse, (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_bootstrap_range_of_identical_values_is_that_value():
    assert metrics.bootstrap_ci([0.5] * 20) == (0.5, 0.5)


def test_paired_difference_range_sits_above_zero_for_a_clear_win_and_spans_zero_for_noise():
    wins = metrics.paired_difference([0.9, 0.8, 0.7, 0.9, 0.8], [0.5, 0.4, 0.3, 0.5, 0.4])
    assert wins[1] > 0
    mixed = metrics.paired_difference([1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1])
    assert mixed[1] < 0 < mixed[2]
