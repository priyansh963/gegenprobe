"""Near-copy detection, written from scratch.

1. Cut a text into shingles: every run of 3 words in a row.
2. Jaccard similarity J = (shingles in both) / (shingles in either). 1 = same shingles, 0 = none shared.
3. MinHash: a short fingerprint of `num_hashes` numbers. For hash function h_i(x) = (a_i * x + b_i) mod p, the fingerprint
   keeps min over all shingles of h_i. For two texts, P(min of A equals min of B) = J (the smallest hash of A union B
   sits in the overlap with probability |A and B| / |A or B|). So the share of equal positions estimates J, with a
   standard error of sqrt(J (1 - J) / num_hashes).
4. Shingles barely notice one changed number ("1,200" -> "1,900" changes 3 shingles of 200), so the numbers are
   compared separately: same shingles but different numbers = an altered copy, not a plain copy.
"""
import hashlib
import random
import re
from collections import Counter
from functools import lru_cache
from typing import Literal

from gegenprobe.bm25 import tokenize

PRIME = (1 << 61) - 1                       # a Mersenne prime, big enough that (a*x + b) mod p behaves like a random hash
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# The setting the store uses: chosen on the tune letters' test cases (see scripts/eval_duplicates.py), so its score there is optimistic.
BEST = {"by_line": True, "mask_numbers": True}
Label = Literal["different", "near_copy", "altered_numbers"]


def shingles(text: str, size: int = 3, by_line: bool = False, mask_numbers: bool = False) -> set[str]:
    """Runs of `size` words. by_line: shingles never cross a line break, so moving a line changes nothing.
    mask_numbers: every number counts as the same word, so a changed number does not move the shingles (the numbers are
    compared on their own in `scores`)."""
    if mask_numbers:
        text = _NUMBER.sub("0", text)
    out: set[str] = set()
    for chunk in (text.split("\n") if by_line else [text]):
        words = tokenize(chunk)
        if not words:
            continue
        if len(words) < size:
            out.add(" ".join(words))
        else:
            out.update(" ".join(words[i:i + size]) for i in range(len(words) - size + 1))
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _base_hash(shingle: str) -> int:
    """A fixed number for a shingle (Python's own hash() changes between runs)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big") % PRIME


@lru_cache(maxsize=8)
def _coefficients(num_hashes: int, seed: int) -> tuple[tuple[int, int], ...]:
    rng = random.Random(seed)
    return tuple((rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_hashes))


def signature(shingle_set: set[str], num_hashes: int = 128, seed: int = 0) -> tuple[int, ...]:
    base = [_base_hash(s) for s in shingle_set]
    if not base:
        return (PRIME,) * num_hashes
    return tuple(min((a * x + b) % PRIME for x in base) for a, b in _coefficients(num_hashes, seed))


def estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """The share of fingerprint positions that agree: an estimate of the Jaccard similarity."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def numbers(text: str) -> Counter:
    return Counter(_NUMBER.findall(text))


# An altered copy has FEW numbers changed. If most numbers differ it is another letter on the same template
# (two patients' lab reports look alike once numbers are masked).
ALWAYS_ALTERED = 4          # up to 2 numbers changed (each change removes one number and adds one) is always an altered copy
MAX_SHARE = 0.3             # otherwise at most this share of the numbers may differ


def number_changes(a: str, b: str) -> tuple[int, int]:
    """(numbers that are in only one of the texts, how many numbers the longer list has)."""
    ca, cb = numbers(a), numbers(b)
    return sum((ca - cb).values()) + sum((cb - ca).values()), max(sum(ca.values()), sum(cb.values()))


def scores(a: str, b: str, num_hashes: int = 128, exact: bool = False, **options) -> tuple[float, tuple[int, int]]:
    """(similarity, (changed numbers, total numbers)). exact=True uses the true Jaccard instead of the MinHash estimate.
    options: by_line, mask_numbers (see `shingles`)."""
    sa, sb = shingles(a, **options), shingles(b, **options)
    sim = jaccard(sa, sb) if exact else estimate(signature(sa, num_hashes), signature(sb, num_hashes))
    return sim, number_changes(a, b)


def classify(sim: float, changes: tuple[int, int], threshold: float = 0.8) -> Label:
    changed, total = changes
    if sim < threshold:
        return "different"
    if changed == 0:
        return "near_copy"
    return "altered_numbers" if changed <= ALWAYS_ALTERED or changed / (2 * total) <= MAX_SHARE else "different"


def compare(a: str, b: str, threshold: float = 0.8, num_hashes: int = 128, exact: bool = False, **options) -> Label:
    return classify(*scores(a, b, num_hashes, exact, **options), threshold)
