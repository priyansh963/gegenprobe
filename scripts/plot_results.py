"""One picture of every method in runs/: how often the right passage is in the top 10.

Usage: python scripts/plot_results.py [split]   ->  runs/<split>_comparison.png
"""
import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

split = sys.argv[1] if len(sys.argv) > 1 else "tune"
results = {}
for path in glob.glob(f"runs/{split}_*.json"):
    name = path.split(f"{split}_", 1)[1][:-5]
    results[name] = json.load(open(path))
if not results:
    sys.exit("no result files in runs/ yet")

names = sorted(results, key=lambda n: results[n]["all"]["recall@10"])
fig, ax = plt.subplots(figsize=(9, 0.6 * len(names) + 2.6))
rows = range(len(names))
for offset, style, colour in ((-0.2, "exact", "#2a6f97"), (0.2, "paraphrase", "#e07a1f")):
    values = [results[n][style]["recall@10"] * 100 for n in names]
    bars = ax.barh([r + offset for r in rows], values, height=0.38, color=colour,
                   label="asked with the same words as the letters" if style == "exact"
                   else "asked in everyday words")
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.0f}%", va="center", fontsize=8)
ax.set_yticks(list(rows))
ax.set_yticklabels([n.replace("_", " ").replace("dense ", "") for n in names])
ax.set_xlim(0, 110)
ax.set_xlabel("Share of correct passages found in the first 10 results (higher is better)")
ax.set_title(f"How well each search method finds the right passage ({split} patients)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(f"runs/{split}_comparison.png", dpi=160)
print(f"wrote runs/{split}_comparison.png")
