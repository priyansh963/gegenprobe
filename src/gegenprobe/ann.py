"""Approximate nearest-neighbour search with random hyperplanes (locality-sensitive hashing), written from scratch.

The idea: draw a random direction r. Two unit vectors u and v with angle theta between them
land on the same side of the plane perpendicular to r with probability 1 - theta/pi
(Charikar 2002). So the sign of r.u is a 1-bit fingerprint that agrees more often for closer vectors.

  bits   : one table's code is `bits` such signs in a row. Two vectors share a whole code
           with probability p**bits, where p = 1 - theta/pi. More bits = smaller buckets = fewer candidates.
  tables : we repeat with `tables` independent sets of planes. A close pair is found if it shares a code
           in at least one table: probability 1 - (1 - p**bits)**tables. More tables = fewer misses.

Search: hash the query, collect everything that shares a bucket in any table (the candidates),
then rank only those candidates by exact cosine. Same add/search interface as dense.DenseIndex.
"""
import numpy as np

from gegenprobe.dense import _unit


def hit_probability(cosine: float, bits: int, tables: int) -> float:
    """Chance that a pair with this cosine similarity shares a bucket in at least one table."""
    p = 1.0 - np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi
    return float(1.0 - (1.0 - p ** bits) ** tables)


class LSHIndex:
    def __init__(self, dim: int, bits: int = 12, tables: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.bits, self.tables = bits, tables
        self._planes = rng.standard_normal((tables * bits, dim)).astype(np.float32)
        self._weights = (1 << np.arange(bits)).astype(np.int64)           # turns `bits` signs into one integer
        self._ids: list[int] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._buckets: list[dict[int, list[int]]] = [{} for _ in range(tables)]
        self.last_candidates = 0                                          # how many vectors the last search compared

    def _codes(self, vectors: np.ndarray) -> np.ndarray:
        """(n, tables) integer codes: the signs of the projections, `bits` per table."""
        signs = (vectors @ self._planes.T > 0).reshape(len(vectors), self.tables, self.bits)
        return signs.astype(np.int64) @ self._weights

    def add(self, pids: list[int], vectors) -> None:
        vectors = _unit(np.asarray(vectors, dtype=np.float32))
        first = len(self._ids)
        self._ids += list(pids)
        self._matrix = np.vstack([self._matrix, vectors])
        for row, codes in enumerate(self._codes(vectors), first):
            for table, code in zip(self._buckets, codes.tolist()):
                table.setdefault(code, []).append(row)

    def search(self, vector, k: int = 5) -> list[tuple[int, float]]:
        if not self._ids:
            return []
        query = _unit(np.asarray(vector, dtype=np.float32)[None, :])
        found: set[int] = set()
        for table, code in zip(self._buckets, self._codes(query)[0].tolist()):
            found.update(table.get(code, ()))
        self.last_candidates = len(found)
        if not found:
            return []
        rows = np.fromiter(found, dtype=np.int64, count=len(found))
        scores = self._matrix[rows] @ query[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._ids[rows[i]], float(scores[i])) for i in order]
