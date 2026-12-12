from gegenprobe import fusion


def test_scores_add_up_across_lists():
    merged = fusion.rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [pid for pid, _ in merged] == [1, 3, 2, 4]
    assert merged[0][1] == 1 / 61 + 1 / 62


def test_a_passage_found_by_only_one_method_still_appears():
    assert {pid for pid, _ in fusion.rrf([[1], [2]])} == {1, 2}


def test_equal_scores_are_ordered_by_id_and_empty_input_gives_nothing():
    assert [pid for pid, _ in fusion.rrf([[7], [5]])] == [5, 7]
    assert fusion.rrf([]) == [] and fusion.rrf([[]]) == []


def test_smaller_k_rewards_the_top_position_more():
    close = fusion.rrf([[1, 2]], k=1)
    far = fusion.rrf([[1, 2]], k=100)
    assert close[0][1] - close[1][1] > far[0][1] - far[1][1]


def test_a_lower_weight_lets_the_other_list_win_a_disagreement():
    lists = [[1, 2], [2, 1]]
    assert fusion.rrf(lists)[0][0] == 1                      # equal weight: tie broken by id
    assert fusion.rrf(lists, weights=[0.2, 1.0])[0][0] == 2  # first list counts for less
