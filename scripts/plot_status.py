"""One picture of how well each claim reader gets the status right on the hand-written hard set.

Reads the files the comparison script saved, so it always shows the latest runs:
    runs/status_hard.json        first run: rules, the ready-made model, the first (under-trained) fine-tuned model
    runs/status_hard_s*.json     the fixed fine-tuned model, one file per seed
    runs/status_hard_v2_s*.json  after adding more two-claim wording (optional)
    runs/status_hard_nophr.json  the same model trained without the varied wording

Usage: python scripts/plot_status.py     ->  runs/status_hard_comparison.png
"""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gegenprobe import claims, metrics

CATEGORY_NAMES = {
    "denied_wording": "Unusual denial wording\n(\"free of\", \"none reported\")",
    "denial_word_inside": "Negation word inside a present claim\n(\"migraine without aura\")",
    "suspected_wording": "Unusual doubt wording\n(\"cannot rule out\", \"likely\")",
    "context": "Bare word under a heading\n(\"Chest pain.\" under \"Excluded\")",
    "abbreviation": "Abbreviations\n(\"Hx of HTN\", \"Neg for CP\")",
    "two_claims": "Two claims in one sentence",
    "subject": "Family members' conditions\n(\"Mother has diabetes\")",
    "time": "Past or current",
    "control": "Easy control sentences",
}
READERS = [("rules", "Cue-word rules", "#9a9a9a", "Cue-word\nrules"),
           ("ready", "Ready-made clinical model", "#2a6f97", "Ready-made\nmodel"),
           ("first", "Our model, first run (under-trained)", "#e9b872", "Ours,\nfirst run"),
           ("fixed", "Our model, fixed (3 seeds)", "#e07a1f", "Ours,\nfixed"),
           ("v2", "Our model, plus more two-claim wording (3 seeds)", "#8c2d04", "Ours,\nv2"),
           ("nophr", "Our model without the varied wording", "#b5838d", "Ours, no\nnew wording")]

examples, _ = claims.load_hard_set()
truth = {e["id"]: e for e in examples}


def load(path):
    data = json.load(open(path))
    return [truth[i] for i in data["examples"]], data["predictions"]


def correct(rows, predicted):
    return [float(e["status"] == p) for e, p in zip(rows, predicted)]


runs = {}   # reader -> list of per-example correctness lists (one per run), plus the rows they refer to
rows, first = load("runs/status_hard.json")
runs["rules"] = [correct(rows, first["rules"]["status"])]
runs["ready"] = [correct(rows, first["ready-made"]["status"])]
runs["first"] = [correct(rows, first["fine-tuned"]["status"])]
seed_files = sorted(glob.glob("runs/status_hard_s[0-9]*.json"))
if not seed_files:
    raise SystemExit("no runs/status_hard_s*.json yet: run scripts/compare_status.py hard --tag s42 first")
runs["fixed"] = []
for path in seed_files:
    seed_rows, predicted = load(path)
    assert [e["id"] for e in seed_rows] == [e["id"] for e in rows]
    runs["fixed"].append(correct(seed_rows, predicted["fine-tuned"]["status"]))
v2_files = sorted(glob.glob("runs/status_hard_v2_s[0-9]*.json"))
if v2_files:
    runs["v2"] = [correct(rows, load(path)[1]["fine-tuned"]["status"]) for path in v2_files]
try:
    runs["nophr"] = [correct(rows, load("runs/status_hard_nophr.json")[1]["fine-tuned"]["status"])]
except FileNotFoundError:
    pass
readers = [r for r in READERS if r[0] in runs]


def accuracy(flags, indices):
    return sum(flags[i] for i in indices) / len(indices)


def summary(key, indices):
    """(bar, low, high): a single run shows its 95% bootstrap range, several seeds show their lowest to highest."""
    scores = [accuracy(flags, indices) for flags in runs[key]]
    if len(scores) > 1:
        return sum(scores) / len(scores), min(scores), max(scores)
    low, high = metrics.bootstrap_ci([runs[key][0][i] for i in indices])
    return scores[0], low, high


fig, (left, right) = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.1, 2.2]})

everything = list(range(len(rows)))
for place, (key, label, colour, short) in enumerate(readers):
    bar, low, high = summary(key, everything)
    left.bar(place, bar * 100, color=colour, width=0.7)
    left.errorbar(place, bar * 100, yerr=[[(bar - low) * 100], [(high - bar) * 100]], color="black", capsize=4, lw=1)
    left.text(place, high * 100 + 2, f"{bar * 100:.0f}%", ha="center", fontsize=10, fontweight="bold")
left.set_xticks(range(len(readers)))
left.set_xticklabels([r[3] for r in readers], fontsize=7.5)
left.set_ylim(0, 112)
left.set_ylabel("Sentences whose status was read correctly (%)")
left.set_title(f"Overall, all {len(rows)} hard sentences")

categories = [c for c in CATEGORY_NAMES if any(e["category"] == c for e in rows)]
categories.sort(key=lambda c: summary("fixed", [i for i, e in enumerate(rows) if e["category"] == c])[0])
height = 0.8 / len(readers)
for n, (key, label, colour, short) in enumerate(readers):
    for place, category in enumerate(categories):
        indices = [i for i, e in enumerate(rows) if e["category"] == category]
        bar, low, high = summary(key, indices)
        y = place + (n - (len(readers) - 1) / 2) * height
        right.barh(y, bar * 100, height=height * 0.92, color=colour, label=label if place == 0 else None)
        right.text(bar * 100 + 1, y, f"{bar * 100:.0f}", va="center", fontsize=7)
right.set_yticks(range(len(categories)))
right.set_yticklabels([f"{CATEGORY_NAMES[c]}  (n={sum(e['category'] == c for e in rows)})" for c in categories], fontsize=8)
right.set_xlim(0, 112)
right.set_xlabel("Status read correctly (%)")
right.set_title("By kind of sentence, worst for our fixed model at the bottom")

for axis in (left, right):
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
fig.suptitle("Reading whether a condition is present, denied or suspected (hand-written hard set)", fontsize=13, y=0.98)
fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.04))
fig.text(0.5, 0.01, "Whiskers on the overall chart: 95% range from re-drawing the sentences for a single run; "
         "lowest to highest over the three seeds for the fixed model. The hard set guided the new training wording, "
         "so it is no longer a blind test.", ha="center", fontsize=8, color="#555")
fig.tight_layout(rect=(0, 0.11, 1, 0.96))
fig.savefig("runs/status_hard_comparison.png", dpi=160)
print("wrote runs/status_hard_comparison.png")
