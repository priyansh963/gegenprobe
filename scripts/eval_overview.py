"""Does the overview question find the planted conflicts? ('Which topics have conflicts in the letters?') on the tune patients.

Gold: the key's planted 'real conflict' pairs, as topics (the allergy group counts as one topic). System: the topics the planner
reports with a VERIFIED real conflict. Pairs the verifier sends to a human are counted separately, never as a found conflict.
Needs the models, so run it on the Mac:  python scripts/eval_overview.py     (about a minute per patient)
Writes runs/overview_eval.json.
"""
import json
from pathlib import Path

from gegenprobe import concepts, metrics, planner, readers
from gegenprobe.session import Session

saved = json.load(open("runs/ledger_tune_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}
read, pair_reader, nli_reader = readers.make()


def canon(c):
    return concepts.link_dictionary(c) or c


rows, found_all, gold_all = [], 0, 0
tp = fp = fn = 0
per_patient = {}
plan = planner.make_plan("Which topics have conflicts in the letters?")
for f in sorted(Path("data/key").glob("P*.json")):
    key = json.loads(f.read_text())
    if key["split"] != "tune":
        continue
    kind_of = {s["id"]: s for d in key["documents"] for s in d["statements"]}
    gold = set()
    for plant in key["plants"]:
        if plant["type"] == "real conflict":
            s = kind_of[plant["statements"][0]]
            gold.add("allergy" if s["kind"] == "allergy" else canon(s["concept"]))
    session = Session(saved, claims, key["patient"], read, pair_reader, nli_reader)
    res = planner.execute(plan, saved, key["patient"], claims, session)
    got = set(res.data["conflict_topics"])
    tp += len(got & gold)
    fp += len(got - gold)
    fn += len(gold - got)
    per_patient[key["patient"]] = {"gold": sorted(gold), "found": sorted(got), "sent_to_human": res.data["sent_to_human"]}
    print(f"{key['patient']}: gold {sorted(gold)}   found {sorted(got)}   sent to a human {res.data['sent_to_human']}")

precision = tp / (tp + fp) if tp + fp else 1.0
recall = tp / (tp + fn) if tp + fn else 1.0
print(f"\ntopics: true positive {tp}, false positive {fp}, missed {fn}")
print(f"precision {precision:.3f}   recall {recall:.3f}   (small numbers: {tp + fn} planted conflict topics in {len(per_patient)} patients)")
json.dump({"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "per_patient": per_patient}, open("runs/overview_eval.json", "w"), indent=1)
