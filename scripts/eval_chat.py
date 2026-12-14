"""Compare the three setups on the 30 everyday questions (datasets/everyday_queries.json). Needs the models, so run on the Mac.

  python scripts/eval_chat.py --limit 2        a quick check that everything runs
  python scripts/eval_chat.py                  the full comparison

system    the frozen evidence system          rag       plain RAG, best --k sentences
rag-all   plain RAG given EVERY sentence      combined  model translates, system decides, wording checked
Writes runs/three_way.json and runs/three_way_review.md (every answer side by side, to be checked by a person).
The prompts must not be changed after seeing these results; if they are, say so in the report.
"""
import argparse
import json
import time
from math import comb

from gegenprobe import chat, dense, llm, readers, router_model

parser = argparse.ArgumentParser()
parser.add_argument("--queries", default="datasets/everyday_queries.json")
parser.add_argument("--arms", default="system,rag,rag-all,combined")
parser.add_argument("--k", type=int, default=10)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--model", default=None)
args = parser.parse_args()

saved = json.load(open("runs/ledger_test_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open("data/claims_test.jsonl"))}
queries = json.load(open(args.queries))[: args.limit or None]
model = llm.Ollama(args.model)
model("Reply with JSON.", "Say ok.", {"type": "object", "properties": {"ok": {"type": "boolean"}}})   # fail early, and load it

reads = readers.make()
net, tok = router_model.load("data/models/router_bge_s42")
router = lambda q: router_model.predict_proba(net, tok, [q])[0]
encoder_model = dense.MODELS["medembed-small"]()
encoder = encoder_model.queries
patients = {p: chat.Patient(p, saved, claims, reads, router=router, encoder=encoder) for p in {q["patient"] for q in queries}}


def run(arm, q):
    patient = patients[q["patient"]]
    if arm == "system":
        ans = patient.asker().ask(q["patient"], q["question"])
        verdict, items, facts = chat.from_answer(ans)
        return chat.Reply(verdict, items, " ".join(ans.lines), "verified system", understood=ans.topic_line or ans.route or "", facts=facts)
    if arm == "rag":
        return chat.rag(model, patient, q["question"], args.k)
    if arm == "rag-all":
        return chat.rag(model, patient, q["question"], 0)
    return chat.combined(model, patient, q["question"], args.k)


arms = args.arms.split(",")
results = []
for q in queries:
    for arm in arms:
        started = time.perf_counter()
        try:
            r = run(arm, q)
            outcome = chat.score(q, r)
        except Exception as error:                      # a crash is a result, not something to hide
            r, outcome = chat.Reply("refused", [], repr(error), "crashed"), "crashed"
        results.append({"id": q["id"], "group": q["group"], "patient": q["patient"], "question": q["question"], "arm": arm, "outcome": outcome,
                        "verdict": r.verdict, "items": r.items, "text": r.text, "source": r.source, "understood": r.understood,
                        "wording_rejected": r.wording_rejected, "ms": (time.perf_counter() - started) * 1000})
        print(f"{q['id']} {arm:9}{outcome:9} {q['question'][:64]}", flush=True)

json.dump({"model": model.model, "k": args.k, "n": len(queries), "results": results}, open("runs/three_way.json", "w"), indent=1)


def of(arm):
    return [r for r in results if r["arm"] == arm]


print(f"\nmodel: {model.model}   k: {args.k}   questions: {len(queries)}")
print(f"{'setup':10}{'correct':>8}{'refused':>8}{'wrong':>7}{'crashed':>8}{'median s':>10}   correct by group")
for arm in arms:
    rs = of(arm)
    count = lambda o: sum(r["outcome"] == o for r in rs)
    groups = "  ".join(f"{g} {sum(r['outcome'] == 'correct' for r in rs if r['group'] == g)}/{sum(r['group'] == g for r in rs)}"
                       for g in ("lookup", "list", "conflict", "absent"))
    print(f"{arm:10}{count('correct'):8}{count('refused'):8}{count('wrong'):7}{count('crashed'):8}{sorted(r['ms'] for r in rs)[len(rs) // 2] / 1000:10.1f}   {groups}")
if "combined" in arms:
    mine = {r["id"]: r["outcome"] == "correct" for r in of("combined")}
    for arm in (a for a in arms if a != "combined"):
        wins = sum(mine[r["id"]] and r["outcome"] != "correct" for r in of(arm))
        losses = sum(not mine[r["id"]] and r["outcome"] == "correct" for r in of(arm))
        n = wins + losses
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
        print(f"combined vs {arm}: wins {wins}, losses {losses}, sign test p = {p:.3f}")
    print(f"combined answers from search only (unverified): {sum(r['source'].startswith('rag') for r in of('combined'))}")
    print(f"combined wordings rejected by the check: {sum(bool(r['wording_rejected']) for r in of('combined'))}")

with open("runs/three_way_review.md", "w") as f:
    f.write("# Three-way comparison: check every answer by hand\n")
    for q in queries:
        f.write(f"\n## {q['id']} ({q['patient']}, {q['group']}): {q['question']}\n\nExpected: `{json.dumps(q['gold'])}`\n\n")
        for r in (x for x in results if x["id"] == q["id"]):
            f.write(f"- **{r['arm']}** [{r['outcome']}] ({r['source']}; {r['understood']}): {r['text']}\n")
print("\nwritten: runs/three_way.json, runs/three_way_review.md")
