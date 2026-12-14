"""What two app screens show: the same question searched in four ways, and the entities and relations of one letter."""
from gegenprobe import entities
from gegenprobe.bm25 import BM25
from gegenprobe.fusion import rrf


def compare_retrieval(sentences: list[dict], query: str, encode=None, k: int = 5) -> dict:
    """{method: [(sentence, score), ...]} for one patient's sentences. Without an encoder only BM25 is run.
    encode: texts -> vectors. The hashing index (LSH) is approximate: it may miss what exact search finds."""
    texts = [f"{s.get('heading', '')} {s['text']}".strip() for s in sentences]
    if not texts or not query.strip():
        return {}
    index = BM25()
    for i, t in enumerate(texts):
        index.add(i, t)
    everything = [(i, s) for i, s in index.search(query, len(texts)) if s > 0]
    out = {"Word search (BM25, from scratch)": everything[:k]}
    if encode is not None:
        import numpy as np
        from gegenprobe import ann, dense
        vectors = np.asarray(encode(texts), dtype=np.float32)
        q = np.asarray(encode([query]), dtype=np.float32)[0]
        exact = dense.DenseIndex()
        exact.add(list(range(len(texts))), vectors)
        near = exact.search(q, len(texts))
        lsh = ann.LSHIndex(vectors.shape[1], bits=6, tables=8)
        lsh.add(list(range(len(texts))), vectors)
        out["Embedding search (MedEmbed, exact)"] = near[:k]
        out["Both merged (reciprocal rank fusion)"] = rrf([[i for i, _ in everything], [i for i, _ in near]])[:k]
        out["Approximate search (LSH, from scratch)"] = lsh.search(q, k)
    return {name: [(sentences[i], float(score)) for i, score in hits] for name, hits in out.items()}


def extract(sentences: list[dict], tagger=None) -> tuple[list[dict], list[dict]]:
    """(entity rows, relation rows) for a list of sentences. tagger: texts -> span lists (the fine-tuned model); with it the
    hybrid reader is used (rules for dose, date and lab; the tagger for the rest), without it the rules alone."""
    found = [entities.extract_rules(s["text"]) for s in sentences]
    if tagger is not None and sentences:
        found = [entities.combine(r, m) for r, m in zip(found, tagger([s["text"] for s in sentences]))]
    things, links = [], []
    for s, spans in zip(sentences, found):
        for start, end, kind in spans:
            things.append({"type": kind, "text": s["text"][start:end], "sentence": s["text"]})
        for relation in sorted(entities.pair_relations(s["text"], spans, f"{s.get('lead', '')} {s.get('heading', '')}")):
            links.append({"relation": relation[0], "from": relation[1], "to": " | ".join(relation[2:]), "sentence": s["text"]})
    return things, links
