"""Scores for a ranked list of passage ids against the set of correct ids."""
import math
import random


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """Share of the correct passages found in the first k results."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    """1 / position of the first correct result, 0 if none."""
    for position, pid in enumerate(ranked, 1):
        if pid in relevant:
            return 1 / position
    return 0.0


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """Rewards correct results near the top. 1.0 means all correct ones come first."""
    gain = sum(1 / math.log2(position + 1)
               for position, pid in enumerate(ranked[:k], 1) if pid in relevant)
    best = sum(1 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return gain / best if best else 0.0


def bootstrap_ci(values: list[float], rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% range for the mean: re-draw the queries with replacement many times."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def paired_difference(a: list[float], b: list[float], rounds: int = 2000, seed: int = 0):
    """Mean of (a - b) over the same queries, with its 95% range. A range above 0 means a really is better."""
    diffs = [x - y for x, y in zip(a, b)]
    low, high = bootstrap_ci(diffs, rounds, seed)
    return sum(diffs) / len(diffs), low, high
