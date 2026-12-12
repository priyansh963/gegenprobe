"""BM25 keyword search, written from scratch.

score(query, passage) = sum over query words w of
    idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))
idf(w) = ln(1 + (N - df + 0.5) / (df + 0.5))
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._counts: dict[int, Counter] = {}   # passage id -> word counts
        self._lengths: dict[int, int] = {}      # passage id -> number of tokens
        self._df: Counter = Counter()           # word -> passages containing it
        self._total_length = 0                  # sum of all passage lengths

    def add(self, pid: int, text: str) -> None:
        tokens = tokenize(text)
        counts = Counter(tokens)
        self._counts[pid] = counts
        self._lengths[pid] = len(tokens)
        self._total_length += len(tokens)
        for word in counts:          # each different word once -> df +1, not +count
            self._df[word] += 1

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        n = len(self._counts)
        if n == 0:
            return []
        avg_length = self._total_length / n
        scores: dict[int, float] = {}
        for word in set(tokenize(query)):      # a repeated query word counts once
            df = self._df.get(word, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for pid, counts in self._counts.items():
                tf = counts.get(word, 0)
                if tf == 0:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self._lengths[pid] / avg_length)
                scores[pid] = scores.get(pid, 0.0) + idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]
