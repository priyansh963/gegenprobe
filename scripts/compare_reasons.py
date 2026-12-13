"""Rules vs ready-made NLI vs fine-tuned pair model on "why do these two claims differ".

    python scripts/compare_reasons.py [--pairs data/models/pairs_bge_s42] [--status data/models/status_bge] [--tag ""]

Sets: tune letters pairs, split into key-labelled (planted or inherited) and policy-labelled, and the 60 hard pairs
(datasets/hard_pairs.csv, labels by Claude following the approved policy, not independently checked).
Rules = our claim reader's status and subject + a dose pattern + the policy. NLI = a ready-made model, read plainly
(contradiction = conflict, entailment = no real difference, neutral = different context). It cannot see doses or dates.
Saves runs/reasons_compare<tag>.json.
"""
import argparse
import csv
import json
import random

from gegenprobe import metrics, nli_model, pair_model, reasons, status_models

parser = argparse.ArgumentParser()
parser.add_argument("--pairs", default="data/models/pairs_bge_s42")
parser.add_argument("--status", default="data/models/status_bge_v2_s42")
parser.add_argument("--nli", default=nli_model.DEFAULT)
parser.add_argument("--tag", default="")
parser.add_argument("--plain-nli", action="store_true", help="NLI sees the bare sentences only (the old setting)")
args = parser.parse_args()

tune = [json.loads(l) for l in open("data/pairs_tune.jsonl")]
hard = []
for row in csv.DictReader(open("datasets/hard_pairs.csv")):
    label = row["his_label"] or row["label"]
    hard.append({"id": row["id"], "label": label,
                 "a": {"text": row["text_a"], "date": row["date_a"], "origin": row["origin_a"], "heading": "", "lead": ""},
                 "b": {"text": row["text_b"], "date": row["date_b"], "origin": row["origin_b"], "heading": "", "lead": ""}})
sets = {"letters, key-labelled": [p for p in tune if p["source"] != "policy"],
        "letters, policy-labelled": [p for p in tune if p["source"] == "policy"],
        "hard pairs": hard}

status_model, status_tok = status_models.load_finetuned(args.status)
def read(items):
    out = status_models.predict_finetuned(status_model, status_tok, items)
    return list(zip(out["status"], out["subject"]))

nli, nli_tok, nli_names = nli_model.load(args.nli)
pair, pair_tok = pair_model.load(args.pairs)

def ranges(correct):
    rng = random.Random(0)
    n = len(correct)
    means = sorted(sum(rng.choices(correct, k=n)) / n for _ in range(1000))
    return means[25], means[974]

results = {}
saved = {}
for name, pairs in sets.items():
    gold = [p["label"] for p in pairs]
    nli_probs = nli_model.predict(nli, nli_tok, nli_names, pairs, context=not args.plain_nli)
    predictions = {"rules": reasons.predict_rules(pairs, read),
                   "NLI only": [reasons.nli_to_class(p) for p in nli_probs],
                   "fine-tuned pair model": pair_model.predict(pair, pair_tok, pairs)}
    saved[name] = [{"id": p["id"], "gold": p["label"], "source": p.get("source", "hard"), "rules": predictions["rules"][i],
                    "pair": predictions["fine-tuned pair model"][i], "nli": nli_probs[i]} for i, p in enumerate(pairs)]
    print(f"\n=== {name} ({len(pairs)} pairs) ===")
    results[name] = {}
    flags = {}
    for method, predicted in predictions.items():
        present = [c for c in reasons.CLASSES if c in gold]          # a class with no pairs in this set must not pull macro-F1 down
        report = {**metrics.classification_report(gold, predicted, reasons.CLASSES), "macro_f1": metrics.classification_report(gold, predicted, present)["macro_f1"]}
        correct = [float(g == p) for g, p in zip(gold, predicted)]
        flags[method] = correct
        low, high = ranges(correct)
        results[name][method] = {"accuracy": report["accuracy"], "range": [low, high], "macro_f1": report["macro_f1"],
                                 "per_class": {c: report[c] for c in reasons.CLASSES}}
        print(f"{method:22} accuracy {report['accuracy']:.3f} [{low:.3f}, {high:.3f}]   macro-F1 {report['macro_f1']:.3f}")
        print("    recall per answer:", "  ".join(f"{c.split()[0]}-{c.split()[1]} {report[c]['recall']:.2f}" if report[c]["support"] else f"{c} -" for c in reasons.CLASSES))
    for a, b in (("fine-tuned pair model", "rules"), ("fine-tuned pair model", "NLI only"), ("rules", "NLI only")):
        mean, low, high = metrics.paired_difference(flags[a], flags[b])
        print(f"  {a} minus {b}: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
        results[name][f"{a} minus {b}"] = [mean, low, high]
    if name == "hard pairs":
        print("  mistakes per method:")
        for method, predicted in predictions.items():
            wrong = [(p["id"], g, q) for p, g, q in zip(pairs, gold, predicted) if g != q]
            print(f"   {method}: {len(wrong)} wrong")
            for pid, g, q in wrong:
                print(f"     {pid}: gold {g}, said {q}")
json.dump(results, open(f"runs/reasons_compare{args.tag}.json", "w"), indent=1)
json.dump(saved, open(f"runs/reasons_predictions{args.tag}.json", "w"), indent=1)   # what the verifier is evaluated on
