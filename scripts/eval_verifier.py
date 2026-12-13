"""Evaluate the verifier on its own, using the predictions saved by compare_reasons.py (runs/reasons_predictions.json).

    python scripts/compare_reasons.py     (once, writes the predictions)
    python scripts/eval_verifier.py [tag]

Part 1, faults made on purpose, on the tune letters pairs (they have real letters to check against). Each case is a CORRECT answer
with one fault added. Catch rate = share of faulty answers that were not passed as verified.
  made-up quote        a sentence that is not in the letter
  negation stripped    the real quote with its 'No history of' / 'Denies' taken off (a dangerous near-miss)
  wrong source         a real quote, but from another letter of the same patient
  swapped dates        the two dates exchanged
  date missing         one date dropped while the answer still says it is a conflict or difference
  wrong date           a date taken from another letter
  wrong heading        the real quote under a different heading than the store holds (the heading can change who it is about)
  wrong answer         a different one of the five answers
Part 2, clean answers: correct answers with nothing wrong. Pass rate shows how often it wrongly stops a good answer.
Part 3, the real pipeline: the answers the rules reader actually gives; how many are verified, abstained, right or wrong.
Seeds are fixed. Faults for the 'wrong answer' type are also made on the hard pairs (no letters, so the letter checks are skipped there).
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from gegenprobe import docmeta, reasons, verifier
from gegenprobe.loading import load_document

TAG = sys.argv[1] if len(sys.argv) > 1 else ""            # e.g. _nlictx reads runs/reasons_predictions_nlictx.json
saved = json.load(open(f"runs/reasons_predictions{TAG}.json"))
rng = random.Random(3)

# ---- evidence for the tune letters pairs
pairs = {p["id"]: p for p in map(json.loads, open("data/pairs_tune.jsonl"))}
keys = {}
for path in sorted(Path("data/key").glob("P*.json")):
    k = json.loads(path.read_text())
    if k["split"] == "tune":
        keys[k["patient"]] = k
text_of, meta_of = {}, {}
for patient, k in keys.items():
    texts = {d["file"]: "\n".join(p.text for p in load_document(Path("data/corpus") / patient / d["file"])) for d in k["documents"]}
    resolved = docmeta.resolve_patient(texts)
    text_of[patient] = texts
    meta_of[patient] = {d["file"]: {"date": resolved[d["file"]]["date"], "origin": d["origin"]} for d in k["documents"]}


stored_claims = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}


def evidence_for(pair):
    return {"text": text_of[pair["patient"]], "meta": meta_of[pair["patient"]], "claims": stored_claims}


def answer_of(pair, label):
    return {"label": label, "a": dict(pair["a"]), "b": dict(pair["b"])}


STRIP = re.compile(r"^(No history of |Denies |Possible |Query |Suspected |No known |No )", re.I)


def faults(pair, predicted_label):
    """name -> faulty answer (a correct answer with one thing wrong), or None when not possible for this pair."""
    out = {}
    good = pair["label"]
    other_files = [f for f in text_of[pair["patient"]] if f not in (pair["a"]["file"], pair["b"]["file"])]
    base = answer_of(pair, good)
    a = answer_of(pair, good); a["a"]["text"] = "Patient has no history of " + a["a"]["text"].rstrip(".").lower() + " in the family."
    out["made-up quote"] = a
    a = answer_of(pair, good); stripped = STRIP.sub("", a["a"]["text"]); a["a"]["text"] = stripped[:1].upper() + stripped[1:]
    out["negation stripped"] = a if stripped != pair["a"]["text"] else None
    a = answer_of(pair, good)
    if other_files:
        a["a"]["file"] = rng.choice(other_files)
    out["wrong source"] = a if other_files else None
    a = answer_of(pair, good); a["a"]["date"], a["b"]["date"] = a["b"]["date"], a["a"]["date"]
    out["swapped dates"] = a if pair["a"]["date"] and pair["b"]["date"] and pair["a"]["date"] != pair["b"]["date"] else None
    a = answer_of(pair, good); a[rng.choice("ab")]["date"] = None
    out["date missing"] = a if good != "cannot tell" else None
    a = answer_of(pair, good)
    dates = sorted({m["date"] for m in meta_of[pair["patient"]].values() if m["date"]} - {pair["a"]["date"], pair["b"]["date"]})
    if dates:
        a["b"]["date"] = rng.choice(dates)
    out["wrong date"] = a if dates else None
    a = answer_of(pair, good); a["a"]["heading"] = "Invented heading"
    out["wrong heading"] = a if pair["a"].get("heading") else None
    out["wrong answer"] = answer_of(pair, rng.choice([c for c in reasons.CLASSES if c != good]))
    return out


def run(case_answer, pair, row, **switches):
    return verifier.verify(case_answer, evidence_for(pair) if pair is not None else None, {"pair": row["pair"], "nli": row["nli"]}, **switches)


def rate(flags):
    if not flags:
        return "n/a"
    r = random.Random(0)
    means = sorted(sum(r.choices(flags, k=len(flags))) / len(flags) for _ in range(1000))
    return f"{sum(flags) / len(flags):.3f} [{means[25]:.3f}, {means[974]:.3f}]  ({int(sum(flags))}/{len(flags)})"


rows = {r["id"]: r for r in saved["letters, key-labelled"] + saved["letters, policy-labelled"]}
print("=== Part 1: faults on the tune letters pairs (catch rate = not passed as verified) ===")
caught = defaultdict(list)
for pid, row in rows.items():
    pair = pairs[pid]
    for name, answer in faults(pair, row["pair"]).items():
        if answer is not None:
            caught[name].append(float(run(answer, pair, row)["verdict"] != verifier.VERIFIED))
for name, flags in caught.items():
    print(f"  {name:20} {rate(flags)}")

import csv

hard_pairs = {}
for row in csv.DictReader(open("datasets/hard_pairs.csv")):
    hard_pairs[row["id"]] = {"id": row["id"], "label": row["his_label"] or row["label"],
        "a": {"text": row["text_a"], "date": row["date_a"], "origin": row["origin_a"], "file": None},
        "b": {"text": row["text_b"], "date": row["date_b"], "origin": row["origin_b"], "file": None}}

SETS = ("letters, key-labelled", "letters, policy-labelled", "hard pairs")


def pair_for(set_name, row):
    return pairs[row["id"]] if set_name != "hard pairs" else None


def answer_for(set_name, row, label):
    source = pairs[row["id"]] if set_name != "hard pairs" else hard_pairs[row["id"]]
    return answer_of(source, label)


print("\n=== Part 2: correct answers, nothing wrong (pass rate = share verified) ===")
for set_name in SETS:
    flags, why = [], defaultdict(int)
    for row in saved[set_name]:
        result = run(answer_for(set_name, row, row["gold"]), pair_for(set_name, row), row)
        flags.append(float(result["verdict"] == verifier.VERIFIED))
        for reason in result["evidence"] + result["readers"]:
            why[reason] += 1
    print(f"  {set_name:26} {rate(flags)}")
    for reason, n in sorted(why.items(), key=lambda x: -x[1])[:4]:
        print(f"       stopped {n}x: {reason}")

print("\n=== Part 2b: wrong answers on the hard pairs (no letters, so only the reader checks can catch them) ===")
flags = []
for row in saved["hard pairs"]:
    wrong = rng.choice([c for c in reasons.CLASSES if c != row["gold"]])
    flags.append(float(run(answer_for("hard pairs", row, wrong), None, row)["verdict"] != verifier.VERIFIED))
print(f"  wrong answer           {rate(flags)}")

print("\n=== Part 3: the answers the rules reader really gives ===")
for set_name in SETS:
    table = defaultdict(int)
    for row in saved[set_name]:
        result = run(answer_for(set_name, row, row["rules"]), pair_for(set_name, row), row)
        shown = result["verdict"] == verifier.VERIFIED
        table[("shown" if shown else "abstained", "right" if row["rules"] == row["gold"] else "wrong")] += 1
    n = len(saved[set_name]); shown = table[("shown", "right")] + table[("shown", "wrong")]
    before = (table[("shown", "right")] + table[("abstained", "right")]) / n
    after = table[("shown", "right")] / shown if shown else float("nan")
    print(f"  {set_name:26} shown right {table[('shown', 'right')]:3}  shown wrong {table[('shown', 'wrong')]:2}  "
          f"abstained right {table[('abstained', 'right')]:2}  abstained wrong {table[('abstained', 'wrong')]:2}   "
          f"accuracy {before:.3f} -> {after:.3f} on the {shown}/{n} shown")

print("\n=== Part 4: which reader check earns its place? (answers from the rules reader; evidence checks always on) ===")
VARIANTS = {"evidence only": dict(use_pair=False, use_nli=False), "evidence + second reader": dict(use_pair=True, use_nli=False),
            "evidence + NLI": dict(use_pair=False, use_nli=True), "all checks": dict(use_pair=True, use_nli=True)}
for set_name in SETS:
    print(f"  {set_name}")
    for name, switches in VARIANTS.items():
        table = defaultdict(int)
        for row in saved[set_name]:
            result = run(answer_for(set_name, row, row["rules"]), pair_for(set_name, row), row, **switches)
            table[("shown" if result["verdict"] == verifier.VERIFIED else "abstained", "right" if row["rules"] == row["gold"] else "wrong")] += 1
        n = len(saved[set_name]); shown = table[("shown", "right")] + table[("shown", "wrong")]
        print(f"     {name:26} shown wrong {table[('shown', 'wrong')]:2}   abstained right {table[('abstained', 'right')]:2}   abstained wrong {table[('abstained', 'wrong')]:2}   shown {shown}/{n}")
