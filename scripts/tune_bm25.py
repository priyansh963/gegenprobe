"""Tune BM25 on the TUNE queries only: k1 x b grid, with and without the heading in the passage text.

Usage: python scripts/tune_bm25.py
Writes runs/tune_bm25_grid.json. The numbers are optimistic (we pick the best setting on the same queries we score),
so the real check is the final test queries, which this script never opens.
"""
import json
from statistics import mean

from gegenprobe import metrics
from gegenprobe.bm25 import BM25

pool = json.load(open("data/tune_pool.json"))
queries = json.load(open("data/tune_queries.json"))
K = 10
K1S = [0.6, 0.9, 1.2, 1.5, 1.8, 2.0]
BS = [0.2, 0.4, 0.6, 0.75, 0.9, 1.0]


def mrr_list(k1, b, with_heading):
    index = BM25(k1, b)
    for p in pool:
        index.add(p["pid"], f"{p['heading']} {p['text']}" if with_heading else p["text"])
    return [metrics.reciprocal_rank([pid for pid, _ in index.search(q["text"], K)], set(q["relevant"])) for q in queries]


results, lists = [], {}
for with_heading in (True, False):
    for k1 in K1S:
        for b in BS:
            values = mrr_list(k1, b, with_heading)
            lists[(with_heading, k1, b)] = values
            row = {"heading": with_heading, "k1": k1, "b": b, "mrr": mean(values)}
            for style in ("exact", "paraphrase", "value"):
                row[style] = mean(v for v, q in zip(values, queries) if q["style"] == style)
            results.append(row)

default = lists[(True, 1.2, 0.75)]
print(f"{'heading':8}{'k1':>5}{'b':>6}{'MRR':>8}{'exact':>8}{'paraph':>8}{'value':>8}   (top 8 of {len(results)}, best first)")
ranked = sorted(results, key=lambda r: -r["mrr"])
for r in ranked[:8]:
    print(f"{str(r['heading']):8}{r['k1']:5}{r['b']:6}{r['mrr']:8.3f}{r['exact']:8.3f}{r['paraphrase']:8.3f}{r['value']:8.3f}")
d = next(r for r in results if r["heading"] and r["k1"] == 1.2 and r["b"] == 0.75)
print(f"\nuntuned default (heading, k1 1.2, b 0.75): MRR {d['mrr']:.3f}  exact {d['exact']:.3f}  paraphrase {d['paraphrase']:.3f}  value {d['value']:.3f}")

best = ranked[0]
diff, low, high = metrics.paired_difference(lists[(best["heading"], best["k1"], best["b"])], default)
print(f"best minus default: {diff:+.3f}  [{low:+.3f} to {high:+.3f}]  (optimistic: best was picked on these same queries)")

print("\nHeading+text vs text-only at the same k1, b (paired difference in MRR, 95% range):")
for k1, b in ((1.2, 0.75), (best["k1"], best["b"])):
    diff, low, high = metrics.paired_difference(lists[(True, k1, b)], lists[(False, k1, b)])
    print(f"  k1 {k1} b {b}:  {diff:+.3f}  [{low:+.3f} to {high:+.3f}]")

print("\nMRR grid, heading+text (rows k1, columns b):")
print("      " + "".join(f"{b:7}" for b in BS))
for k1 in K1S:
    print(f"{k1:6}" + "".join(f"{mean(lists[(True, k1, b)]):7.3f}" for b in BS))

json.dump(results, open("runs/tune_bm25_grid.json", "w"), indent=1)
