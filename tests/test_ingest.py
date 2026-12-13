import json
from pathlib import Path

from gegenprobe import ingest
from gegenprobe.doctype import DocumentTypeClassifier, text_of

CLAIMS = {(r["file"], r["text"], r["heading"]): r for r in map(json.loads, open("data/claims_tune.jsonl"))}
KEY = json.load(open("data/key/P01.json"))
LETTERS = [{"file": d["file"], "path": Path("data/corpus/P01") / d["file"], "origin": d["origin"]} for d in KEY["documents"]]


def read_all(items):          # the answer key's own labels, so this tests ingest and not the models
    out = []
    for i in items:
        c = next((v for (f, t, h), v in CLAIMS.items() if t == i["text"] and h == i["heading"]), None)
        out.append((c["status"], c["subject"], c["time"]) if c else ("present", "patient", "current"))   # header lines have no concept
    return out


def test_state_has_a_ledger_pairs_and_evidence_for_every_letter():
    state = ingest.build_state("P01", LETTERS, read_all)
    assert state["saved"]["ledger"] and state["saved"]["pairs"]
    assert set(state["evidence"]["text"]) == {l["file"] for l in LETTERS}
    assert sum(1 for x in state["letters"] if x["date"]) >= len(LETTERS) - 1


def test_ledger_matches_the_key_ledger_for_the_same_patient():
    state = ingest.build_state("P01", LETTERS, read_all)
    mine = sorted((r["file"], r["text"], r["concept"], r["status"]) for r in state["saved"]["ledger"])
    ref = json.load(open("runs/ledger_tune_key_dictionary.json"))
    theirs = sorted((r["file"], r["text"], r["concept"], r["status"]) for r in ref["ledger"] if r["patient"] == "P01")
    assert mine == theirs
    assert len(state["saved"]["pairs"]) == len([p for p in ref["pairs"] if p["patient"] == "P01"])


def test_adding_one_letter_changes_only_that_patients_state():
    before = ingest.build_state("P01", LETTERS[:-1], read_all)
    after = ingest.build_state("P01", LETTERS, read_all)
    assert len(after["saved"]["ledger"]) > len(before["saved"]["ledger"])
    assert {r["file"] for r in after["saved"]["ledger"]} - {r["file"] for r in before["saved"]["ledger"]} == {LETTERS[-1]["file"]}


def test_document_types_are_filled_by_the_classifier():
    clf = DocumentTypeClassifier().fit([text_of(l["path"]) for l in LETTERS], [d["type"] for d in KEY["documents"]])
    state = ingest.build_state("P01", LETTERS, read_all, typer=clf.predict)
    assert {x["file"]: x["type"] for x in state["letters"]}["P01_01_discharge.pdf"] == "discharge"
    assert all(c["doc_type"] != "unknown" for c in state["claims"].values())
