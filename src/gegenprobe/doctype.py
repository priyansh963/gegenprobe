"""What kind of letter is this? discharge, clinic note, lab report, medicine list, referral or follow-up.

A multinomial Naive Bayes over the words of the whole document, written from scratch (the same idea as the router's baseline):
  log P(type | text) = log P(type) + sum over words of log( (count(word, type) + 1) / (all words of that type + V) )
It works on the text only, never on the file name or the file format, so a letter called 'scan_0042.pdf' is still classified.
Needs no model, trains in milliseconds, and an upload can be classified the moment it arrives.
"""
import math
import re
from collections import Counter

from gegenprobe.loading import load_document

TYPES = ["discharge", "clinic_note", "lab_report", "medicine_list", "referral", "follow_up"]
# How many times the letterhead words count. Chosen on the tune letters from {1, 3, 6, 10}: 6 and 10 tie at 66/66, so the smaller one.
# The price: when the letterhead is missing, the heavy weight sits on header junk and accuracy falls (0.74 -> 0.62 on the tune letters).
HEAD_WEIGHT = 6
_WORD = re.compile(r"[a-z][a-z'-]+")


def text_of(path) -> str:
    return "\n".join(p.text for p in load_document(path))


def features(text: str) -> list[str]:
    """Words, word pairs (so 'on admission' counts as a phrase), and the first words of the letter marked as the letterhead.
    The model learns for itself that the letterhead is where a letter names its own type; nothing says so by hand."""
    words = _WORD.findall(text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])] + [f"head:{w}" for w in words[:4]] * HEAD_WEIGHT


class DocumentTypeClassifier:
    def fit(self, texts: list[str], labels: list[str]):
        self.classes = sorted(set(labels))
        self.prior = Counter(labels)
        self.counts = {c: Counter() for c in self.classes}
        for text, label in zip(texts, labels):
            self.counts[label].update(features(text))
        self.vocab = {f for c in self.classes for f in self.counts[c]}
        self.total = {c: sum(self.counts[c].values()) for c in self.classes}
        self.n = len(labels)
        return self

    def scores(self, text: str) -> dict:
        feats = features(text)
        out = {}
        for c in self.classes:
            s = math.log((self.prior[c] + 1) / (self.n + len(self.classes)))
            for f in feats:
                s += math.log((self.counts[c][f] + 1) / (self.total[c] + len(self.vocab)))
            out[c] = s
        return out

    def predict(self, texts: list[str]) -> list[str]:
        return [max(self.scores(t).items(), key=lambda kv: kv[1])[0] for t in texts]

    def predict_proba(self, text: str) -> dict:
        s = self.scores(text)
        top = max(s.values())
        exp = {c: math.exp(v - top) for c, v in s.items()}
        z = sum(exp.values())
        return {c: v / z for c, v in exp.items()}
