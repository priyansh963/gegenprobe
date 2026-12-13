"""Choose the smallest trusted gap between the best and second-best topic, on the hard link set.

Rule being tested: link by meaning only if similarity >= tau AND (best - second best) >= margin; otherwise say nothing.
The margin is chosen on the 'dev' half (same procedure as the cut-off); the 'test' half is scored once at the end.
Saves runs/link_margin.json, which scripts/answer.py reads.   Usage: python scripts/compare_margin.py
Note: the gap here is measured against ALL topics; inside answer.py it is measured against the patient's own topics,
which can only be a larger gap, so this is the stricter setting.
"""
import csv
import json

from gegenprobe import concepts, dense, metrics

tau = float(json.load(open("runs/linking_compare.json"))["tau"])
hard = list(csv.DictReader(open("datasets/hard_links.csv")))
for row in hard:
    row["truth"] = row["his_concept"].strip() or row["concept"]
    row["truth"] = None if row["truth"] == "none" else row["truth"]

linker = concepts.EmbeddingLinker(dense.MODELS["medembed-small"]().queries, threshold=tau)
tops = [linker.top_concepts(r["mention"], None, 2) for r in hard]
for r, top in zip(hard, tops):
    r["best"], r["score"], r["gap"] = top[0][0], top[0][1], concepts.gap_of(top)


def answers(row, margin):
    meaning = row["best"] if row["score"] >= tau and row["gap"] >= margin else None
    return concepts.link_hybrid(row["mention"], meaning)


def correct(rows, margin):
    return [answers(r, margin) == r["truth"] for r in rows]


def wrong_links(rows, margin):
    """Answered with a topic that is not the truth (the costly error)."""
    return sum(1 for r in rows if answers(r, margin) not in (None, r["truth"]))


dev = [r for r in hard if r["split"] == "dev"]
test = [r for r in hard if r["split"] == "test"]
grid = [round(x / 100, 2) for x in range(0, 21)]
print(f"cut-off {tau}. Dev half ({len(dev)} mentions): hybrid accuracy and wrong links by margin")
print(f"{'margin':>7}{'accuracy':>10}{'wrong links':>13}")
accs = {m: sum(correct(dev, m)) / len(dev) for m in grid}
for m in grid:
    print(f"{m:7.2f}{accs[m]:10.3f}{wrong_links(dev, m):13d}")
best_acc = max(accs.values())
# among the margins with the best dev accuracy, take the middle of the plateau (not an edge)
plateau = [m for m in grid if accs[m] == best_acc]
margin = plateau[len(plateau) // 2]
print(f"\nbest dev accuracy {best_acc:.3f} for margins {plateau[0]} to {plateau[-1]}; chosen (middle): {margin}")

print(f"\nTest half ({len(test)} mentions), scored once:")
for name, m in (("cut-off only (margin 0)", 0.0), (f"cut-off + margin {margin}", margin)):
    ok = correct(test, m)
    print(f"  {name:28} accuracy {sum(ok) / len(ok):.3f}  wrong links {wrong_links(test, m)}")
base, new = [float(x) for x in correct(test, 0.0)], [float(x) for x in correct(test, margin)]
diff, low, high = metrics.paired_difference(new, base)
print(f"  difference in accuracy: {diff:+.3f}  [{low:+.3f} to {high:+.3f}]")

print("\nMentions the margin refuses on the test half:")
for r in test:
    if r["score"] >= tau and r["gap"] < margin:
        print(f"  {r['mention']!r:44} best {r['best']} {r['score']:.2f} gap {r['gap']:.2f} truth {r['truth']}")
json.dump({"margin": margin, "tau": tau, "dev_accuracy": best_acc}, open("runs/link_margin.json", "w"))
