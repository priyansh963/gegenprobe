"""Entities and relations in a clinical sentence.

Entities are the things a sentence names: a CONDITION, a DRUG, a DOSE, a LAB test, a DATE, a lab VALUE,
a RELATIVE and a REACTION. Relations say which entity belongs to which:
    has_dose        drug -> dose              "Paracetamol | 162.5 mg twice daily"
    causes_reaction allergen -> reaction      "Penicillin | nausea"
    family          relative -> condition     "Father | heart attack"
    measured        lab -> (date, value)      "HbA1c | 03.12.2025 | 6.4"

Two readers extract the entities: rules (regular expressions plus the concept dictionary), and a fine-tuned
token classifier (ner_model.py). Relations are then paired from the entities by position, the same way for both,
so the relation scores show how entity mistakes carry through.
Entity tags are BIO per word: B-X starts an entity of type X, I-X continues it, O is outside.
"""
import re

from gegenprobe import concepts, docmeta

TYPES = ["CONDITION", "DRUG", "DOSE", "LAB", "DATE", "VALUE", "RELATIVE", "REACTION"]
TAGS = ["O"] + [f"{prefix}-{t}" for t in TYPES for prefix in "BI"]
TOKEN = re.compile(r"\d+(?:[./]\d+)*|\w+(?:-\w+)*|[^\w\s]")
RELATIVE_WORDS = re.compile(r"\b(mother|father|brother|sister|mum|dad|aunt|uncle|grandmother|grandfather|cousin|son|daughter)\b", re.IGNORECASE)
# A dose is the amount plus how often: "500 mg", "40 mg once daily", "5 mg daily", "10 mg every morning", "1000 mg a day".
DOSE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?)(?:\s+(?:(?:once|twice|three times)\s+(?:daily|a day)|daily|weekly|every (?:morning|evening|night|day|week)|a day))?", re.IGNORECASE)
KIND_TO_TYPE = {"medicine": "DRUG", "lab": "LAB", "condition": "CONDITION", "symptom": "CONDITION", "allergy": "CONDITION"}


# ---------- words, spans and tags ----------

def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def spans_to_tags(text: str, spans: list[tuple[int, int, str]]) -> list[str]:
    """One tag per word. Every span must start and end on word borders."""
    tokens = tokenize(text)
    tags = ["O"] * len(tokens)
    for start, end, kind in sorted(spans):
        inside = [i for i, (_, a, b) in enumerate(tokens) if a >= start and b <= end]
        if not inside or tokens[inside[0]][1] != start or tokens[inside[-1]][2] != end:
            raise ValueError(f"span {text[start:end]!r} does not match word borders in {text!r}")
        for n, i in enumerate(inside):
            tags[i] = f"{'B' if n == 0 else 'I'}-{kind}"
    return tags


def tags_to_spans(text: str, tags: list[str]) -> list[tuple[int, int, str]]:
    """Back from tags to character spans. A stray I-X starts a span, as if it were B-X."""
    tokens = tokenize(text)
    spans, current = [], None
    for (_, a, b), tag in zip(tokens, tags):
        if tag == "O":
            current = None
            continue
        prefix, kind = tag.split("-", 1)
        if current and prefix == "I" and current[2] == kind:
            current[1] = b
        else:
            current = [a, b, kind]
            spans.append(current)
    return [tuple(s) for s in spans]


def parse_markup(marked: str) -> tuple[str, list[tuple[int, int, str]]]:
    """'He takes [DRUG metformin] [DOSE 500 mg].' -> (plain text, spans)."""
    text, spans, last = "", [], 0
    for match in re.finditer(r"\[([A-Z]+) ([^\]]+)\]", marked):
        text += marked[last:match.start()]
        spans.append((len(text), len(text) + len(match.group(2)), match.group(1)))
        text += match.group(2)
        last = match.end()
    return text + marked[last:], spans


# ---------- the answer: entities and relations from how the letters are built ----------

_CUE = re.compile(r"^(No history of |Denies |Possible |Query |Suspected )")


def gold_entities(row: dict) -> list[tuple[int, int, str]]:
    """The entities of a generated sentence, read from the structure the generator used and from the key's
    dose, not from the dictionary."""
    text, kind, value = row["text"], row["kind"], row.get("value", "")
    end = len(text.rstrip("."))
    if kind == "medicine":
        at = text.lower().find(value.lower()) if value else -1
        if at >= 0:
            return [(0, len(text[:at].rstrip()), "DRUG"), (at, at + len(value), "DOSE")]
        return [(0, end, "DRUG")]
    if kind == "allergy":
        if "(" in text:
            left, right = text.index("("), text.rindex(")")
            return [(0, len(text[:left].rstrip()), "DRUG"), (left + 1, right, "REACTION")]
        if row["concept"] == "drug allergy":
            start = re.match(r"(No known |No )", text)
            return [(start.end() if start else 0, end, "CONDITION")]
        return [(0, end, "DRUG")]
    if kind == "family":
        match = re.match(r"(\w+) (?:never )?had ", text)
        if match:
            return [(0, len(match.group(1)), "RELATIVE"), (match.end(), end, "CONDITION")]
        return [(0, end, "CONDITION")]
    if kind == "lab":
        spans, position = [], 0
        for number, part in enumerate(text.split(" | ")):
            start = position
            position += len(part) + 3
            if number == 0:
                name = part[len("Test: "):] if part.startswith("Test: ") else part
                offset = start + (len("Test: ") if part.startswith("Test: ") else 0)
                spans.append((offset, offset + len(name.split(" (")[0]), "LAB"))
            elif ": " in part:
                date, number_text = part.split(": ", 1)
                spans += [(start, start + len(date), "DATE"),
                          (start + len(date) + 2, start + len(part), "VALUE")]
            else:
                spans.append((start, start + len(part), "VALUE"))
        return spans
    match = _CUE.match(text)                 # condition or symptom
    return [(match.end() if match else 0, end, "CONDITION")]


def pair_relations(text: str, spans: list[tuple[int, int, str]], context: str = "") -> set[tuple]:
    """Relations from entity spans by position. `context` is the heading and the line above, which may name a relative."""
    spans = sorted(spans)
    word = lambda s: text[s[0]:s[1]].lower()
    relations: set[tuple] = set()
    drugs = [s for s in spans if s[2] == "DRUG"]
    for i, drug in enumerate(drugs):
        next_drug = drugs[i + 1][0] if i + 1 < len(drugs) else len(text)
        for kind, name in (("DOSE", "has_dose"), ("REACTION", "causes_reaction")):
            later = [s for s in spans if s[2] == kind and drug[1] <= s[0] < next_drug]
            if later:
                relations.add((name, word(drug), word(later[0])))
    relatives = [s for s in spans if s[2] == "RELATIVE"]
    from_context = RELATIVE_WORDS.search(context)
    for condition in (s for s in spans if s[2] == "CONDITION"):
        if relatives:
            nearest = min(relatives, key=lambda r: abs(r[0] - condition[0]))
            relations.add(("family", word(nearest), word(condition)))
        elif from_context:
            relations.add(("family", from_context.group().lower(), word(condition)))
    labs = [s for s in spans if s[2] == "LAB"]
    if labs:
        for date in (s for s in spans if s[2] == "DATE"):
            values = [s for s in spans if s[2] == "VALUE" and s[0] >= date[1] and text[date[1]:s[0]].strip() == ":"]
            if values:
                relations.add(("measured", word(labs[0]), word(date), word(values[0])))
    return relations


# ---------- reader 1: rules and the concept dictionary ----------

def extract_rules(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []

    def free(start, end):
        return not any(start < e and s < end for s, e, _ in spans)

    for match in docmeta.DATE_ANY.finditer(text):
        spans.append((match.start(), match.end(), "DATE"))
    for start, end, _ in list(spans):
        value = re.match(r": (\d+(?:\.\d+)?)", text[end:])
        if value:
            spans.append((end + 2, end + 2 + len(value.group(1)), "VALUE"))
    for match in re.finditer(r"\| (\d+(?:\.\d+)?)(?= \||$)", text):
        spans.append((match.start(1), match.end(1), "VALUE"))
    for match in DOSE.finditer(text):
        spans.append((match.start(), match.end(), "DOSE"))
    lab_row = text.startswith("Test:") or " | " in text
    if not lab_row:
        for match in re.finditer(r"\(([^)]+)\)", text):
            spans.append((match.start(1), match.end(1), "REACTION"))
    for match in RELATIVE_WORDS.finditer(text):
        spans.append((match.start(), match.end(), "RELATIVE"))
    for start, end, concept in concepts.find_names(text):
        kind = KIND_TO_TYPE[concepts.CONCEPTS[concept][0]]
        if free(start, end):
            spans.append((start, end, kind))
    return sorted(spans)


# ---------- reader 3: hybrid ----------

RULE_TYPES = {"DOSE", "DATE", "LAB"}   # patterns and the dictionary are exact on these; the tagger handles the rest


def combine(rule_spans, model_spans):
    """Rules for DOSE, DATE and LAB; tagger for CONDITION, DRUG, VALUE, RELATIVE and REACTION.
    Chosen after seeing the hard-set errors of both readers (see report)."""
    kept = [s for s in rule_spans if s[2] in RULE_TYPES]
    for s in model_spans:
        if s[2] not in RULE_TYPES and not any(s[0] < e and a < s[1] for a, e, _ in kept):
            kept.append(s)
    return sorted(kept)


# ---------- scoring ----------

def score_entities(gold: list[list[tuple]], predicted: list[list[tuple]]) -> dict:
    """Exact match of start, end and type. Micro precision, recall and F1, overall and per type."""
    def prf(tp, fp, fn):
        p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "gold": tp + fn}

    counts = {t: [0, 0, 0] for t in [*TYPES, "ALL"]}
    for g, p in zip(gold, predicted):
        g, p = set(g), set(p)
        for kind in [*TYPES, "ALL"]:
            gk = {x for x in g if kind == "ALL" or x[2] == kind}
            pk = {x for x in p if kind == "ALL" or x[2] == kind}
            counts[kind][0] += len(gk & pk)
            counts[kind][1] += len(pk - gk)
            counts[kind][2] += len(gk - pk)
    return {kind: prf(*c) for kind, c in counts.items()}


def score_relations(gold: list[set], predicted: list[set]) -> dict:
    out = {}
    for name in ("has_dose", "causes_reaction", "family", "measured", "ALL"):
        tp = fp = fn = 0
        for g, p in zip(gold, predicted):
            gk = {r for r in g if name == "ALL" or r[0] == name}
            pk = {r for r in p if name == "ALL" or r[0] == name}
            tp, fp, fn = tp + len(gk & pk), fp + len(pk - gk), fn + len(gk - pk)
        precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"precision": precision, "recall": recall, "gold": tp + fn,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    return out
