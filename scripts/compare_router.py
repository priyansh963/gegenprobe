"""Rule baseline vs Naive Bayes (from scratch) vs fine-tuned router, on the selection questions. Then: what does routing do to search?

    python scripts/compare_router.py [--model data/models/router_bge_s42] [--tag ""]

Part 1: which kind of question is it (accuracy with a 95% range, recall per kind, confusion, mistakes).
Part 2: search quality (MRR, from the saved runs of the tune queries) on the selection questions that are tune queries:
        exact -> BM25, anything else -> dense MedEmbed. Compared with always-BM25, always-dense and the perfect router.
Note: the best epoch was chosen on these same selection questions, so Part 1 is a little optimistic for the fine-tuned model.
The final numbers come from the 50 test queries, written later and used once.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from gegenprobe import metrics, router

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="data/models/router_bge_s42")
parser.add_argument("--tag", default="")
args = parser.parse_args()
read = lambda p: [json.loads(l) for l in open(p)]
train, select = read("data/router_train.jsonl"), read("data/router_select.jsonl")
texts, gold = [r["text"] for r in select], [r["label"] for r in select]

predictions = {"rule baseline": [router.rule_router(t) for t in texts],
               "Naive Bayes": router.NaiveBayes().fit([r["text"] for r in train], [r["label"] for r in train]).predict(texts)}
if Path(args.model, "weights.pt").exists():
    from gegenprobe import router_model
    net, tok = router_model.load(args.model)
    predictions["fine-tuned BGE"] = router_model.predict(net, tok, texts)
else:
    print(f"(no model at {args.model}: run scripts/train_router.py on the Mac)")


def ranges(flags, rounds=1000):
    rng = random.Random(0)
    means = sorted(sum(rng.choices(flags, k=len(flags))) / len(flags) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


print(f"=== Part 1: kind of question ({len(select)} selection questions: {dict(Counter(gold))}) ===")
flags, saved = {}, {}
for name, predicted in predictions.items():
    report = metrics.classification_report(gold, predicted, router.CLASSES)
    flags[name] = [float(g == p) for g, p in zip(gold, predicted)]
    low, high = ranges(flags[name])
    print(f"{name:16} accuracy {report['accuracy']:.3f} [{low:.3f}, {high:.3f}]  macro-F1 {report['macro_f1']:.3f}")
    print("    recall:", "  ".join(f"{c} {report[c]['recall']:.2f}" for c in router.CLASSES))
    confusion = Counter((g, p) for g, p in zip(gold, predicted) if g != p)
    print("    mistakes (true -> said):", dict(sorted(confusion.items(), key=lambda kv: -kv[1])))
    saved[name] = {"accuracy": report["accuracy"], "range": [low, high], "macro_f1": report["macro_f1"],
                   "recall": {c: report[c]["recall"] for c in router.CLASSES}}
best = max(predictions, key=lambda n: sum(flags[n]))
for name in predictions:
    if name != best:
        mean, low, high = metrics.paired_difference(flags[best], flags[name])
        print(f"  {best} minus {name}: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
print(f"\nmistakes of {best}:")
for t, g, p in zip(texts, gold, predictions[best]):
    if g != p:
        print(f"   {g} -> {p}: {t}")

print("\n=== Part 2: search quality on the selection questions that are tune queries (MRR) ===")
bm25 = json.load(open("runs/tune_bm25_heading_and_text.json"))["per_query"]["mrr"]
dense = json.load(open("runs/tune_dense_medembed-small_text.json"))["per_query"]["mrr"]
idx = [i for i, r in enumerate(select) if r["qid"] is not None]
qids = [select[i]["qid"] for i in idx]
true_class = [gold[i] for i in idx]
rows = {"always BM25": [bm25[q] for q in qids], "always dense": [dense[q] for q in qids],
        "perfect router": [bm25[q] if c == "exact" else dense[q] for q, c in zip(qids, true_class)]}
for name, predicted in predictions.items():
    rows[f"routed by {name}"] = [bm25[q] if predicted[i] == "exact" else dense[q] for q, i in zip(qids, idx)]
for name, values in rows.items():
    low, high = metrics.bootstrap_ci(values)
    print(f"{name:32} MRR {sum(values) / len(values):.3f} [{low:.3f}, {high:.3f}]   ({len(values)} queries)")
base = rows["always dense"]
for name in rows:
    if name.startswith("routed"):
        mean, low, high = metrics.paired_difference(rows[name], base)
        print(f"  {name} minus always dense: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
saved["search"] = {n: sum(v) / len(v) for n, v in rows.items()}
json.dump(saved, open(f"runs/router_compare{args.tag}.json", "w"), indent=1)
