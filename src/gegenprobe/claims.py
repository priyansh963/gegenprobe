"""Claims: one sentence of a patient document, with the context needed to read it.

Training and scoring examples are built the way the real pipeline sees text: the loader
splits a document into passages, each passage has a heading, and a short line such as
"Ruled out:" can sit in the passage just above. Labels come from the answer key.
Status says whether the claim is present, denied or suspected. Subject says whether it is
about the patient or a relative (a denied family claim stays denied). Time says whether the
sentence describes now or an earlier time (history, "had", a dated event), so that a past
stroke is never mixed up with a current one.
"""
import json
import re
from pathlib import Path

from gegenprobe.loading import load_document

_SENTENCE_END = re.compile(r"(?<=\.)\s+(?=[A-Z])")
STATUSES = ["present", "denied", "suspected"]
SUBJECTS = ["patient", "relative"]
TIMES = ["current", "past"]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences. A dot inside a number (2.5 mg) is not a sentence end."""
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def document_sentences(path) -> list[dict]:
    """Every sentence of a document with its heading and the short line above it, in reading order."""
    out, previous = [], ""
    for passage in load_document(path):
        lead = previous if previous.endswith(":") and len(previous) <= 40 else ""
        for sentence in split_sentences(passage.text):
            out.append({"text": sentence, "heading": passage.heading, "lead": lead})
        previous = passage.text.strip()
    return out


def labels_from_key(statement: dict) -> tuple[str, str]:
    status = "present" if statement["status"] == "family" else statement["status"]
    return status, ("patient" if statement["subject"] == "patient" else "relative")


def time_from_text(text: str) -> str:
    """The letters carry no time label. The only past wording they write is 'No history of X'."""
    return "past" if norm(text).startswith("no history of") else "current"


def build_examples(split: str, key_dir="data/key", corpus_dir="data/corpus") -> tuple[list[dict], int]:
    """Labelled sentences for the patients in a split, and how many key statements could not be matched."""
    examples, missed = [], 0
    for path in sorted(Path(key_dir).glob("P*.json")):
        key = json.loads(path.read_text())
        if key["split"] != split:
            continue
        for document in key["documents"]:
            sentences = document_sentences(Path(corpus_dir) / key["patient"] / document["file"])
            position = 0
            for statement in document["statements"]:
                found = next((i for i in range(position, len(sentences))
                              if norm(sentences[i]["text"]) == norm(statement["text"])), None)
                if found is None:
                    missed += 1
                    continue
                position = found + 1
                status, subject = labels_from_key(statement)
                examples.append({**sentences[found], "id": statement["id"], "patient": key["patient"],
                                 "file": document["file"], "doc_type": document["type"], "status": status,
                                 "subject": subject, "time": time_from_text(sentences[found]["text"]), "target": "",
                                 "kind": statement["kind"], "concept": statement["concept"],
                                 "value": statement["value"]})
    return examples, missed


DENY = re.compile(r"\b(no|not|never|denies|denied|nkda|without|negative|absent|ruled out)\b")
SUSPECT = re.compile(r"\b(possible|query|suspected|probable|likely|\?)")
RELATIVE = re.compile(r"\b(mother|father|sister|brother|parent|uncle|aunt|grandmother|grandfather|family)\b")


def rule_status(example: dict, use_context: bool) -> str:
    """Cue-word baseline. With use_context it also reads the heading and the line above."""
    text = norm(example["text"])
    if use_context:
        text = norm(f"{example['lead']} {example['heading']} {example['text']}")
    if DENY.search(text):
        return "denied"
    if SUSPECT.search(text):
        return "suspected"
    return "present"


def rule_subject(example: dict, use_context: bool) -> str:
    text = norm(example["text"])
    if use_context:
        text = norm(f"{example['lead']} {example['heading']} {example['text']}")
    return "relative" if RELATIVE.search(text) else "patient"


PAST = re.compile(r"\b(history of|h/o|hx|had|died|previously|prior|past|ago|(19|20)\d\d)\b")


def rule_time(example: dict, use_context: bool) -> str:
    text = norm(example["text"])
    if use_context:
        text = norm(f"{example['lead']} {example['heading']} {example['text']}")
    return "past" if PAST.search(text) else "current"


def load_hard_set(path="datasets/hard_claims.csv") -> tuple[list[dict], int]:
    """Hard examples. A label he wrote in his_status / his_subject / his_time replaces mine. Also returns how many are reviewed."""
    import csv
    examples, reviewed = [], 0
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            status = row["his_status"].strip() or row["status"]
            subject = row["his_subject"].strip() or row["subject"]
            time = row["his_time"].strip() or row["time"]
            reviewed += bool(row["his_status"].strip() or row["his_subject"].strip() or row["his_time"].strip())
            examples.append({"id": row["id"], "category": row["category"], "heading": row["heading"],
                             "lead": row["lead"], "text": row["text"], "target": row["target"],
                             "status": status, "subject": subject, "time": time})
    return examples, reviewed
