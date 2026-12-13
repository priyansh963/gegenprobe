"""Print how close the meaning linker thinks a phrase is to each topic. Changes nothing.

Usage: python scripts/link_scores.py P01 "blood thinner" "painkiller" ...
Shows the 5 closest topics overall, and the 5 closest among the patient's own topics, with the gap between 1st and 2nd.
"""
import json
import sys

from gegenprobe import concepts, dense

patient, phrases = sys.argv[1], sys.argv[2:]
saved = json.load(open("runs/ledger_tune_model_dictionary.json"))
mine = {r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"}
tau = float(json.load(open("runs/linking_compare.json"))["tau"])
linker = concepts.EmbeddingLinker(dense.MODELS["medembed-small"]().queries, threshold=tau)
print(f"cut-off {tau}\n")
for phrase in phrases:
    for label, allowed in (("all topics", None), (f"{patient}'s topics", mine)):
        top = linker.top_concepts(concepts.mention_of(phrase), allowed, 5)
        gap = top[0][1] - top[1][1] if len(top) > 1 else 0.0
        print(f"{phrase!r:32}{label:14} " + "  ".join(f"{c} {v:.2f}" for c, v in top) + f"   (gap 1st-2nd {gap:.2f})")
    print()
