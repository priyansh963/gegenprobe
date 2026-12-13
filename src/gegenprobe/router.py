"""The query router: which kind of question is this? (so the right search or filter is used.)

Four kinds:
    exact     the record's own words, a name, a number or a dose ('metformin 500 mg', 'HbA1c 7.2')  -> keyword search (BM25)
    meaning   a description in other words ('pill for high blood pressure')                          -> meaning search (dense)
    time      the question depends on when ('before 2024', 'latest', 'first mentioned')             -> search, then a date filter on the ledger
    relation  the question depends on who or what is connected ('the brother', 'caused by', 'who wrote')  -> search, then a subject/relation filter
Labelling policy (decided by Claude, to be reviewed by Priyansh): if a question has a time word it is `time`; otherwise if it
names a relative, a cause or a writer it is `relation`; otherwise it is `exact` when it uses the record's own terms or numbers
and `meaning` when it describes them in other words. exact and value queries of the tune set are both `exact`.

Here: the labels, a hand-written rule baseline and a Naive Bayes baseline written from scratch. The fine-tuned model is router_model.py.
"""
import math
import re
from collections import Counter

CLASSES = ["exact", "meaning", "time", "relation"]

TIME = re.compile(r"\b(before|after|since|until|latest|newest|most recent|recent|earliest|oldest|first|last|previous|current|currently|"
                  r"as of|between|during|today|yesterday|year|month|20\d\d|19\d\d|january|february|march|april|may|june|july|"
                  r"august|september|october|november|december)\b", re.IGNORECASE)
RELATION = re.compile(r"\b(brother|sister|mother|father|family|relatives?|sibling|son|daughter|parent|caused?|linked|interacts?|"
                      r"referred|wrote|written|supplied|ordered|side effects?|belongs?|tied to|connection|why)\b", re.IGNORECASE)


def rule_router(text: str) -> str:
    """The hand-written baseline. Time words first, then relation words, then: short or with a number means exact."""
    if TIME.search(text):
        return "time"
    if RELATION.search(text):
        return "relation"
    if re.search(r"\d", text) or len(text.split()) <= 2:
        return "exact"
    return "meaning"


def _features(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9.]+", text.lower())
    grams = []
    for w in words:
        padded = f"<{w}>"
        grams += [padded[i:i + 3] for i in range(len(padded) - 2)]
    return [f"w:{w}" for w in words] + [f"c:{g}" for g in grams] + [f"len:{min(len(words), 8)}"]


class NaiveBayes:
    """Multinomial Naive Bayes over words, letter triples and the number of words. Written from scratch.
    log P(class | text) = log P(class) + sum over features of log( (count(feature, class) + 1) / (all counts in class + V) )"""

    def fit(self, texts: list[str], labels: list[str]):
        self.prior = Counter(labels)
        self.counts = {c: Counter() for c in CLASSES}
        for text, label in zip(texts, labels):
            self.counts[label].update(_features(text))
        self.vocab = {f for c in CLASSES for f in self.counts[c]}
        self.total = {c: sum(self.counts[c].values()) for c in CLASSES}
        self.n = len(labels)
        return self

    def scores(self, text: str) -> dict:
        feats = _features(text)
        out = {}
        for c in CLASSES:
            s = math.log((self.prior[c] + 1) / (self.n + len(CLASSES)))
            for f in feats:
                s += math.log((self.counts[c][f] + 1) / (self.total[c] + len(self.vocab)))
            out[c] = s
        return out

    def predict(self, texts: list[str]) -> list[str]:
        return [max(self.scores(t).items(), key=lambda kv: kv[1])[0] for t in texts]
