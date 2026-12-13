"""Where does the time go? Times every stage of a pair answer on the 8 tune patients (all topics that have candidate pairs).

Also saves every pair the verifier did NOT verify (sent to a human) to runs/abstentions_tune.json, so they can be read.
Needs the models, so run it on the Mac:  python scripts/latency.py        (a few minutes)
Writes runs/latency.json and runs/abstentions_tune.json.
"""
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from gegenprobe import dense, pipeline, readers, router_model
from gegenprobe.bm25 import BM25
from gegenprobe.session import Session

now = time.perf_counter
saved = json.load(open("runs/ledger_tune_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}
QUESTIONS = ["does the patient have essential hypertension", "pill for high blood pressure", "allergies recorded before 2024",
             "does the brother have high blood pressure", "what medicines were given at discharge", "latest allergy",
             "is the patient on metformin", "relatives with the same illness as the patient", "blood thinner", "polyp"]

# ---- one-off costs
t = now(); net, tok = router_model.load("data/models/router_bge_s42"); router_load = now() - t
router_model.predict_proba(net, tok, QUESTIONS[:1])                                   # warm-up
t = now()
for q in QUESTIONS:
    router_model.predict_proba(net, tok, [q])
router_ms = (now() - t) / len(QUESTIONS) * 1000
t = now(); encoder = dense.MODELS["medembed-small"](); linker_load = now() - t
encoder.queries(["warm up"])
t = now()
for q in QUESTIONS:
    encoder.queries([q])
link_ms = (now() - t) / len(QUESTIONS) * 1000

# ---- reader wrappers that add up their own time
acc = defaultdict(float)
read, pair_reader, nli_reader = readers.make()


def timed(name, fn):
    def run(*a, **k):
        t = now()
        out = fn(*a, **k)
        acc[name] += now() - t
        return out
    return run


status_r, pair_r, nli_r = timed("status model", read), timed("pair model", pair_reader), timed("NLI model", nli_reader)

patients = sorted(json.loads(f.read_text())["patient"] for f in Path("data/key").glob("P*.json") if json.loads(f.read_text())["split"] == "tune")
rows, abstained, cold = [], [], None
for patient in patients:
    topics = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] in ("condition", "medicine")})
    corpus = [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] not in ("lab", "allergy")]
    texts = [f"{claims[r['id']]['heading']} {r['text']}" for r in corpus]
    t = now(); index = BM25()
    for i, text in enumerate(texts):
        index.add(i, text)
    index.search("blood pressure pills", 5)
    bm25_ms = (now() - t) * 1000
    for concept, allergy in [(c, False) for c in topics] + [(None, True)]:
        t = now(); selected = pipeline.select_pairs(saved, patient, concept, allergy); select_ms = (now() - t) * 1000
        if not selected:
            continue
        session = Session(saved, claims, patient, status_r, pair_r, nli_r)
        if cold is None:                                                    # the very first pair answer also loads the three models
            acc.clear(); t = now(); session.evidence(); ev = now() - t
            t = now(); session.answer_topic(concept, allergy=allergy); cold = {"evidence_seconds": ev, "first_answer_with_model_loading_seconds": now() - t}
            session = Session(saved, claims, patient, status_r, pair_r, nli_r)
        t = now(); session.evidence(); evidence_ms = (now() - t) * 1000
        acc.clear()
        t = now(); out = session.answer_topic(concept, allergy=allergy); total_ms = (now() - t) * 1000
        readers_ms = {k: v * 1000 for k, v in acc.items()}
        n = len(out["pairs"])
        rows.append({"patient": patient, "topic": "allergy" if allergy else concept, "pairs": n, "total_ms": total_ms,
                     "evidence_ms": evidence_ms, "select_pairs_ms": select_ms, "bm25_topic_ms": bm25_ms, **readers_ms,
                     "verifier_and_rules_ms": total_ms - sum(readers_ms.values())})
        for r in out["records"]:
            if r["check"]["verdict"] != "verified":
                a, b = r["pair"]["a"], r["pair"]["b"]
                abstained.append({"patient": patient, "topic": rows[-1]["topic"], "verdict": r["check"]["verdict"], "answer": r["answer"],
                                  "pair_model": r["pair_model"], "nli_reading": r["nli_reading"], "check": r["check"],
                                  "a": [a["text"], a["file"], a["date"]], "b": [b["text"], b["file"], b["date"]]})

STAGES = ["evidence_ms", "status model", "pair model", "NLI model", "verifier_and_rules_ms"]
for r in rows:
    for s in STAGES:
        r.setdefault(s, 0.0)
pairs = sum(r["pairs"] for r in rows)
print(f"\n{len(rows)} topic answers, {pairs} pairs, {len(patients)} patients")
print(f"\nOne-off costs: router load {router_load:.1f}s, MedEmbed load {linker_load:.1f}s, first pair answer incl. loading the three readers "
      f"{cold['first_answer_with_model_loading_seconds']:.1f}s")
print(f"Per question: router {router_ms:.1f} ms, MedEmbed meaning link {link_ms:.1f} ms, BM25 topic guess {mean(r['bm25_topic_ms'] for r in rows):.2f} ms")
print(f"\nPer topic answer (warm), median / mean ms over {len(rows)} answers:")
for s in ["select_pairs_ms"] + STAGES + ["total_ms"]:
    vals = [r[s] for r in rows]
    print(f"  {s:24}{median(vals):9.1f}{mean(vals):9.1f}")
print(f"\nPer pair: {sum(r['total_ms'] for r in rows) / pairs:.1f} ms on average. Reading the letters for the verifier's quote check "
      f"costs {mean(r['evidence_ms'] for r in rows):.0f} ms once per patient session (not included above).")
share = {s: sum(r[s] for r in rows) / sum(r["total_ms"] for r in rows) for s in STAGES[1:]}
print("Share of the answer time:", "  ".join(f"{s} {v:.0%}" for s, v in share.items()))
print(f"\n{len(abstained)} pairs were not verified (sent to a human); see runs/abstentions_tune.json")
json.dump({"one_off": {"router_load_s": router_load, "linker_load_s": linker_load, **cold}, "per_question_ms": {"router": router_ms, "meaning_link": link_ms},
           "rows": rows, "share": share}, open("runs/latency.json", "w"), indent=1)
json.dump(abstained, open("runs/abstentions_tune.json", "w"), indent=1, default=str)
