"""Score retrieval methods on the tune queries. Writes runs/<split>_<method>.json and prints tables.

Usage:  python scripts/compare_retrieval.py [split] [method ...]
Methods: bm25_text_only | bm25_heading_and_text | dense:<model>:<text|heading>
         rrf:<method>+<method>[+...]   (merge; write 0.3*<method> to give a method less weight)
         oracle:<exact method>|<paraphrase method>|<value method>   (perfect router, an upper bound)
         dense-all | rrf-trial | weight-trial | oracle-trial        (ready-made sets)
Models:  bge-small, medembed-small, pubmedbert, medcpt
"""
import json
import sys
import time
from collections import defaultdict
from statistics import mean

from gegenprobe import dense, fusion, metrics
from gegenprobe.bm25 import BM25

split = sys.argv[1] if len(sys.argv) > 1 else "tune"
pool = json.load(open(f"data/{split}_pool.json"))
queries = json.load(open(f"data/{split}_queries.json"))
K = 10          # results we score
DEPTH = 50      # how deep each method's list is before merging
RRF_K = 60
_encoders = {}
style_of = {q["text"]: q["style"] for q in queries}      # only the oracle router may look at this
STYLES = [style for style in ("exact", "paraphrase", "value") if style in set(style_of.values())] + ["all"]


def encoder_for(model: str):
    if model not in _encoders:
        _encoders[model] = dense.MODELS[model]()
    return _encoders[model]


def bm25_method(with_heading: bool):
    index = BM25()
    for p in pool:
        index.add(p["pid"], f"{p['heading']} {p['text']}" if with_heading else p["text"])
    return (lambda text, k: [pid for pid, _ in index.search(text, k)]), 0.0


def encode_cost_ms(model: str) -> float | None:
    """Average milliseconds to turn one query into a vector (needs the model installed)."""
    try:
        encoder = encoder_for(model)
    except ImportError:
        return None
    texts = sorted({q["text"] for q in queries})[:40]
    encoder.queries(texts[:2])                     # warm-up
    started = time.perf_counter()
    for text in texts:
        encoder.queries([text])
    return (time.perf_counter() - started) / len(texts) * 1000


def dense_method(model: str, with_heading: bool):
    label, mode = dense.LABELS[model], "heading" if with_heading else "text"
    items = [(p["heading"], p["text"]) for p in pool]
    keys = [f"{h}\n{t}" for h, t in items]
    vectors = dense.cached("data/cache", f"{label}|passages|{mode}", keys,
                           lambda _: encoder_for(model).passages(items, with_heading))
    wanted = sorted({q["text"] for q in queries})
    query_vectors = dense.cached_each("data/cache", f"{label}|queries", wanted, lambda t: encoder_for(model).queries(t))
    by_text = dict(zip(wanted, query_vectors))
    index = dense.DenseIndex()
    index.add([p["pid"] for p in pool], vectors)
    return (lambda text, k: [pid for pid, _ in index.search(by_text[text], k)]), encode_cost_ms(model)


def build(name: str):
    """Returns (search function, encoding ms per query or None if it could not be measured)."""
    if name.startswith("oracle:"):
        exact, paraphrase, value = (build(part) for part in name[7:].split("|"))
        chosen = {"exact": exact, "paraphrase": paraphrase, "value": value}
        costs = [c for _, c in chosen.values()]
        # the oracle only runs one method per query, so its cost is the average of the three
        total = None if any(c is None for c in costs) else sum(costs) / 3
        return (lambda text, k: chosen[style_of[text]][0](text, k)), total
    if name.startswith("rrf:"):
        weights, parts = [], []
        for part in name[4:].split("+"):
            weight, _, rest = part.partition("*")
            weights.append(float(weight) if rest else 1.0)
            parts.append(build(rest or part))
        costs = [cost for _, cost in parts]
        total = None if any(c is None for c in costs) else sum(costs)
        searches = [search for search, _ in parts]
        return (lambda text, k: [pid for pid, _ in fusion.rrf([s(text, DEPTH) for s in searches], RRF_K, weights)][:k]), total
    if name == "bm25_text_only":
        return bm25_method(False)
    if name == "bm25_heading_and_text":
        return bm25_method(True)
    _, model, mode = name.split(":")
    return dense_method(model, mode == "heading")


PRESETS = {
    "dense-all": [f"dense:{m}:{mode}" for m in dense.LABELS for mode in ("text", "heading")],
    "weight-trial": [f"rrf:{w}*bm25_heading_and_text+dense:medembed-small:text" for w in (0.1, 0.2, 0.3, 0.5)],
    "oracle-trial": [
        "oracle:rrf:bm25_heading_and_text+dense:medembed-small:text|dense:medembed-small:text|rrf:bm25_heading_and_text+dense:medembed-small:text",
        "oracle:bm25_heading_and_text|dense:medembed-small:text|bm25_heading_and_text",
        "oracle:dense:medembed-small:text|dense:medembed-small:text|bm25_heading_and_text",
    ],
    "rrf-trial": [
        "rrf:bm25_heading_and_text+dense:medembed-small:text",
        "rrf:bm25_heading_and_text+dense:medcpt:heading",
        "rrf:bm25_heading_and_text+dense:bge-small:heading",
        "rrf:dense:medembed-small:text+dense:medcpt:heading",
        "rrf:bm25_heading_and_text+dense:medembed-small:text+dense:medcpt:heading",
    ],
}
names = []
for arg in sys.argv[2:] or ["bm25_text_only", "bm25_heading_and_text"]:
    names += PRESETS.get(arg, [arg])

per_query = {}      # name -> {"recall": [...], "mrr": [...], "ndcg": [...], "style": [...]}
summary = {}
print(f"{'method':62}{'style':11}{'recall@10':>10}{'MRR':>7}{'nDCG@10':>9}{'ms/query':>10}")
for name in names:
    started = time.perf_counter()
    search, encode_ms = build(name)
    setup = time.perf_counter() - started
    scores = {"style": [], "recall": [], "mrr": [], "ndcg": []}
    started = time.perf_counter()
    for q in queries:
        ranked, relevant = search(q["text"], K), set(q["relevant"])
        scores["style"].append(q["style"])
        scores["recall"].append(metrics.recall_at_k(ranked, relevant, K))
        scores["mrr"].append(metrics.reciprocal_rank(ranked, relevant))
        scores["ndcg"].append(metrics.ndcg_at_k(ranked, relevant, K))
    search_ms = (time.perf_counter() - started) / len(queries) * 1000
    total_ms = None if encode_ms is None else search_ms + encode_ms
    per_query[name] = scores
    result = {"setup_seconds": setup, "search_ms_per_query": search_ms, "encode_ms_per_query": encode_ms,
              "total_ms_per_query": total_ms}
    for style in STYLES:
        picked = [i for i, s in enumerate(scores["style"]) if style == "all" or s == style]
        result[style] = {"queries": len(picked)}
        for metric, key in (("recall@10", "recall"), ("mrr", "mrr"), ("ndcg@10", "ndcg")):
            values = [scores[key][i] for i in picked]
            result[style][metric] = mean(values)
            result[style][metric + "_range"] = metrics.bootstrap_ci(values)
        r = result[style]
        shown = "n/a" if total_ms is None else f"{total_ms:.2f}"
        print(f"{name:62}{style:11}{r['recall@10']:10.3f}{r['mrr']:7.3f}{r['ndcg@10']:9.3f}{shown:>10}")
    summary[name] = result
    json.dump({**result, "per_query": scores}, open(f"runs/{split}_{name.replace(':', '_').replace('+', '_and_')}.json", "w"))

print("\nMRR on all queries with its 95% range (ranges that overlap are not a real difference):")
for name in sorted(names, key=lambda n: -summary[n]["all"]["mrr"]):
    low, high = summary[name]["all"]["mrr_range"]
    print(f"  {name:62}{summary[name]['all']['mrr']:.3f}  [{low:.3f} to {high:.3f}]")

print("\nDoes the merge beat each of its parts? (difference in MRR, 95% range; a range above 0 = real gain)")
for name in names:
    if not name.startswith("rrf:"):
        continue
    for part in name[4:].split("+"):
        if part not in per_query:
            continue
        for style in STYLES:
            picked = [i for i, s in enumerate(per_query[name]["style"]) if style == "all" or s == style]
            diff, low, high = metrics.paired_difference([per_query[name]["mrr"][i] for i in picked],
                                                        [per_query[part]["mrr"][i] for i in picked])
            print(f"  {name.split(':', 1)[1][:44]:44} vs {part[:36]:36}{style:11}{diff:+.3f}  [{low:+.3f} to {high:+.3f}]")
