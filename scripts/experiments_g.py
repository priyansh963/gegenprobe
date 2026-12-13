"""Part G experiments on the tune queries. One mode per run; each writes runs/experiments_g_<mode>.json.

  python scripts/experiments_g.py depth     how many results each search keeps before the merge   (cached vectors, no model needed)
  python scripts/experiments_g.py ann       exact search vs LSH, on a corpus made bigger          (cached vectors, no model needed)
  python scripts/experiments_g.py chunk     how much text goes into one passage                    (needs the embedding model)

Embedding model: medembed-small, passages without headings (the setting the router uses).
"""
import json
import sys
import time
from statistics import mean

import numpy as np

from gegenprobe import ann, dense, fusion, metrics
from gegenprobe.bm25 import BM25

MODE = sys.argv[1] if len(sys.argv) > 1 else "depth"
MODEL = "medembed-small"
LABEL = dense.LABELS[MODEL]
pool = json.load(open("data/tune_pool.json"))
queries = json.load(open("data/tune_queries.json"))
K, RRF_K = 10, 60
_encoder = []


def encoder():
    if not _encoder:
        _encoder.append(dense.MODELS[MODEL]())
    return _encoder[0]


def query_vectors():
    wanted = sorted({q["text"] for q in queries})
    vectors = dense.cached_each("data/cache", f"{LABEL}|queries", wanted, lambda t: encoder().queries(t))
    return dict(zip(wanted, vectors))


def passage_vectors(items):
    """items: list of (heading, text). Text only, as the router does."""
    keys = [f"{h}\n{t}" for h, t in items]
    return dense.cached("data/cache", f"{LABEL}|passages|text", keys, lambda _: encoder().passages(items, False))


def score(ranked_per_query):
    rr = [metrics.reciprocal_rank(r, set(q["relevant"])) for r, q in zip(ranked_per_query, queries)]
    rc = [metrics.recall_at_k(r, set(q["relevant"]), K) for r, q in zip(ranked_per_query, queries)]
    return {"mrr": mean(rr), "mrr_range": metrics.bootstrap_ci(rr), "recall@10": mean(rc), "per_query_mrr": rr}


def save(result):
    json.dump(result, open(f"runs/experiments_g_{MODE}.json", "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------
if MODE == "depth":
    qv = query_vectors()
    bm = BM25()
    for p in pool:
        bm.add(p["pid"], f"{p['heading']} {p['text']}")
    di = dense.DenseIndex()
    di.add([p["pid"] for p in pool], passage_vectors([(p["heading"], p["text"]) for p in pool]))
    result, base = {}, None
    print(f"{'depth':>6}{'merge MRR':>11}{'range':>20}{'recall@10':>11}   (BM25 alone / dense alone MRR at the same depth)")
    for depth in (5, 10, 20, 50, 100, 200, 478):
        lists = [(bm.search(q["text"], depth), di.search(qv[q["text"]], depth)) for q in queries]
        merged = [[pid for pid, _ in fusion.rrf([[p for p, _ in a], [p for p, _ in b]], RRF_K)][:K] for a, b in lists]
        s = score(merged)
        alone_bm = score([[p for p, _ in a][:K] for a, _ in lists])["mrr"]
        alone_de = score([[p for p, _ in b][:K] for _, b in lists])["mrr"]
        result[depth] = {k: v for k, v in s.items() if k != "per_query_mrr"} | {"bm25_alone": alone_bm, "dense_alone": alone_de}
        if depth == 50:
            base = s["per_query_mrr"]
        result[depth]["per_query_mrr"] = s["per_query_mrr"]
        low, high = s["mrr_range"]
        print(f"{depth:6}{s['mrr']:11.3f}   [{low:.3f}, {high:.3f}]{s['recall@10']:11.3f}   ({alone_bm:.3f} / {alone_de:.3f})")
    print("\npaired difference in merge MRR against depth 50 (our setting), 95% range:")
    for depth, r in result.items():
        if depth != 50:
            d, low, high = metrics.paired_difference(r["per_query_mrr"], base)
            r["vs_50"] = [d, low, high]
            print(f"  depth {depth:3}: {d:+.3f} [{low:+.3f}, {high:+.3f}]")
    for r in result.values():
        del r["per_query_mrr"]
    save({str(k): v for k, v in result.items()})

# ---------------------------------------------------------------------------------------------------------
elif MODE == "ann":
    qv = query_vectors()
    base = np.asarray(passage_vectors([(p["heading"], p["text"]) for p in pool]), dtype=np.float32)
    base_ids = [p["pid"] for p in pool]
    rng = np.random.default_rng(0)
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    base = unit(base)
    Q = unit(np.vstack([qv[q["text"]] for q in queries]).astype(np.float32))

    # 1. does the maths hold? empirical chance that two vectors share a code vs the formula
    print("collision check (pairs of real passages, 1 table of 12 bits, 400 random planes sets):")
    a, b = base[rng.integers(0, len(base), 3000)], base[rng.integers(0, len(base), 3000)]
    cos = (a * b).sum(1)
    close = np.argsort(-cos)[:300]
    planes = rng.standard_normal((12 * 40, base.shape[1])).astype(np.float32)
    bits_a, bits_b = (a @ planes.T > 0).reshape(3000, 40, 12), (b @ planes.T > 0).reshape(3000, 40, 12)
    same = (bits_a == bits_b).all(2).mean(1)
    theory = np.array([ann.hit_probability(c, 12, 1) for c in cos])
    print(f"  mean |measured - formula| over 3000 pairs: {np.abs(same - theory).mean():.3f}   "
          f"(measured {same.mean():.3f}, formula {theory.mean():.3f})")

    def grow(n):
        """n vectors: the real ones plus made-up neighbours (a blend of two real passages plus a little noise)."""
        extra = n - len(base)
        if extra <= 0:
            return base
        i, j = rng.integers(0, len(base), extra), rng.integers(0, len(base), extra)
        w = rng.uniform(0.3, 0.7, (extra, 1)).astype(np.float32)
        fake = unit(w * base[i] + (1 - w) * base[j] + 0.05 * rng.standard_normal((extra, base.shape[1])).astype(np.float32))
        return np.vstack([base, fake])

    settings = [(6, 16), (8, 8), (8, 16), (10, 16), (12, 16), (16, 32)]
    result = {}
    print(f"\n{'corpus':>8} {'method':16}{'agrees with exact':>19}{'MRR':>7}{'candidates':>11}{'ms/query':>10}   (the 183 tune queries)")
    for n in (478, 10_000, 100_000, 300_000):
        vectors = grow(n)
        ids = base_ids + list(range(10**6, 10**6 + n - len(base_ids)))
        exact = dense.DenseIndex()
        exact.add(ids, vectors)
        started = time.perf_counter()
        truth = [[p for p, _ in exact.search(v, K)] for v in Q]
        exact_ms = (time.perf_counter() - started) / len(Q) * 1000
        exact_mrr = score(truth)["mrr"]
        print(f"{n:8} {'exact':16}{1.0:19.3f}{exact_mrr:7.3f}{n:11}{exact_ms:10.2f}")
        result[n] = {"exact": {"agree": 1.0, "mrr": exact_mrr, "candidates": n, "ms": exact_ms}}
        for bits, tables in settings:
            index = ann.LSHIndex(vectors.shape[1], bits, tables, seed=1)
            index.add(ids, vectors)
            found, cands = [], []
            started = time.perf_counter()
            for v in Q:
                found.append([p for p, _ in index.search(v, K)])
                cands.append(index.last_candidates)
            ms = (time.perf_counter() - started) / len(Q) * 1000
            agree = mean(len(set(f) & set(t)) / K for f, t in zip(found, truth))
            mrr = score(found)["mrr"]
            name = f"LSH {bits}b x {tables}t"
            print(f"{n:8} {name:16}{agree:19.3f}{mrr:7.3f}{mean(cands):11.0f}{ms:10.2f}")
            result[n][name] = {"agree": agree, "mrr": mrr, "candidates": mean(cands), "ms": ms}
    save({str(k): v for k, v in result.items()})

# ---------------------------------------------------------------------------------------------------------
elif MODE == "chunk":
    # chunks of w neighbouring lines of one file ("section" = lines under the same heading, "file" = the whole letter)
    qv = query_vectors()

    def make_chunks(mode):
        groups, current, last = [], [], None
        for p in pool:
            key = (p["file"], p["heading"]) if mode == "section" else p["file"]
            boundary = key != last if mode in ("section", "file") else len(current) == mode
            if current and boundary:
                groups.append(current)
                current = []
            current.append(p)
            last = key
        groups.append(current)
        return [{"pid": i, "heading": g[0]["heading"], "text": " ".join(x["text"] for x in g), "pids": {x["pid"] for x in g}}
                for i, g in enumerate(groups)]

    result = {}
    print(f"{'chunk':10}{'chunks':>7}{'words':>7}  {'BM25 MRR':>9}{'dense MRR':>10}{'merged MRR':>11}   (relevant chunk = holds at least one relevant line)")
    for mode in (1, 2, 4, "section", "file"):
        chunks = make_chunks(mode)
        relevant = [{c["pid"] for c in chunks if c["pids"] & set(q["relevant"])} for q in queries]
        bm = BM25()
        for c in chunks:
            bm.add(c["pid"], f"{c['heading']} {c['text']}")
        di = dense.DenseIndex()
        di.add([c["pid"] for c in chunks], np.asarray(dense.cached(
            "data/cache", f"{LABEL}|chunks|{mode}", [c["text"] for c in chunks],
            lambda _: encoder().passages([(c["heading"], c["text"]) for c in chunks], False))))
        rows = {}
        for name, search in (("bm25", lambda q: [p for p, _ in bm.search(q["text"], K)]),
                             ("dense", lambda q: [p for p, _ in di.search(qv[q["text"]], K)]),
                             ("merged", lambda q: [p for p, _ in fusion.rrf([[p for p, _ in bm.search(q["text"], 50)],
                                                                          [p for p, _ in di.search(qv[q["text"]], 50)]], RRF_K)][:K])):
            rr = [metrics.reciprocal_rank(search(q), r) for q, r in zip(queries, relevant)]
            rows[name] = {"mrr": mean(rr), "mrr_range": metrics.bootstrap_ci(rr)}
        words = mean(len(c["text"].split()) for c in chunks)
        result[str(mode)] = {"chunks": len(chunks), "words": words, **rows}
        print(f"{str(mode):10}{len(chunks):7}{words:7.1f}  {rows['bm25']['mrr']:9.3f}{rows['dense']['mrr']:10.3f}{rows['merged']['mrr']:11.3f}")
    save(result)
else:
    raise SystemExit("mode: depth | ann | chunk")
