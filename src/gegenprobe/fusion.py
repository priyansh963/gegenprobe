"""Reciprocal rank fusion: merge several ranked lists into one.

A passage scores the sum of 1 / (k + position) over every list it appears in
(position starts at 1). Only positions are used, never the raw scores, so lists
from different methods (BM25 scores, cosine similarities) can be mixed safely.
"""


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, pid in enumerate(ranking, 1):
            scores[pid] = scores.get(pid, 0.0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
