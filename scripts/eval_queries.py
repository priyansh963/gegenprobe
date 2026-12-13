"""Run the 50 independent test questions (datasets/test_queries.json) through the whole system and score them against the key.

  python scripts/build_ledger.py test --labels model --final        (once: the ledger of the test patients, read by our status model)
  python scripts/eval_queries.py --final [--variant full|no-router|no-planner|plain-nli]

Variants (ablations; every one needs the models, so run on the Mac):
  full         everything on
  no-router    no router: no multi-step plans; the topic is found by dictionary, then BM25 (the meaning link is not used)
  no-planner   router on, but a multi-step question is answered as one step
  plain-nli    the NLI model sees bare sentences (before the context change)
Rules: the system is FROZEN before this run. Fix a bug in this script if it breaks; never change the system to fit a result.
Writes runs/test_queries_<variant>.json (one entry per question) and prints a table.
"""
import argparse
import json
import time
from collections import defaultdict

from gegenprobe import metrics, readers, scoring
from gegenprobe.ask import Asker

parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="full", choices=["full", "no-router", "no-planner", "plain-nli"])
parser.add_argument("--split", default="test")
parser.add_argument("--queries", default="datasets/test_queries.json")
parser.add_argument("--ledger", default=None)
parser.add_argument("--status", default="data/models/status_bge_v2_s42")
parser.add_argument("--pairs", default="data/models/pairs_bge_s42")
parser.add_argument("--router", default="data/models/router_bge_s42")
parser.add_argument("--final", action="store_true", help="required for the test split")
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()
if args.split == "test" and not args.final:
    raise SystemExit("The test questions are for the final numbers. Add --final when you really mean it.")

ledger = args.ledger or f"runs/ledger_{args.split}_model_dictionary.json"
saved = json.load(open(ledger))
claims = {r["id"]: r for r in map(json.loads, open(f"data/claims_{args.split}.jsonl"))}
queries = json.load(open(args.queries))[: args.limit or None]

router = None
if args.variant != "no-router":
    from gegenprobe import router_model
    net, tok = router_model.load(args.router)
    router = lambda question: router_model.predict_proba(net, tok, [question])[0]
asker = Asker(saved, claims, readers.make(args.status, args.pairs, nli_context=args.variant != "plain-nli"), router=router,
              use_planner=args.variant != "no-planner")

results = []
for q in queries:
    started = time.perf_counter()
    try:
        ans = asker.ask(q["patient"], q["question"])
        r = scoring.score(q, ans)
    except Exception as error:                      # a crash is a result, not something to hide
        r = {"id": q["id"], "group": q["group"], "patient": q["patient"], "route": None, "outcome": "crashed", "detail": {"error": repr(error)}}
    r["question"], r["ms"] = q["question"], (time.perf_counter() - started) * 1000
    results.append(r)
    print(f"{r['id']} {r['group']:9}{r['outcome']:10} {q['question'][:70]}")

json.dump(results, open(f"runs/test_queries_{args.variant}.json", "w"), indent=1, default=str)
print(f"\nvariant: {args.variant}   ledger: {ledger}")
print(f"{'group':10}{'n':>4}{'correct':>9}{'wrong':>7}{'abstained':>11}{'refused':>9}{'missing':>9}{'crashed':>9}   accuracy [95% range]")
groups = defaultdict(list)
for r in results:
    groups[r["group"]].append(r)
groups["ALL"] = results
for name, rs in groups.items():
    count = lambda o: sum(r["outcome"] == o for r in rs)
    flags = [float(r["outcome"] == "correct") for r in rs]
    low, high = metrics.bootstrap_ci(flags)
    print(f"{name:10}{len(rs):4}{count('correct'):9}{count('wrong'):7}{count('abstained'):11}{count('refused'):9}{count('missing'):9}{count('crashed'):9}"
          f"   {sum(flags) / len(flags):.3f} [{low:.3f}, {high:.3f}]")
conf = [r for r in results if r["group"] == "conflict" and r["detail"].get("match")]
if conf:
    print(f"\nconflict questions where the planted pair was found ({len(conf)}): which reader gets the label right?")
    for name, key in (("rules reader (what we answer with)", "rules"), ("fine-tuned pair model alone", "pair_model"), ("NLI alone", "nli_only")):
        print(f"  {name:36}{sum(r['detail'][key] == r['detail']['gold'] for r in conf)}/{len(conf)}")
    print(f"  verifier: verified {sum(r['detail']['verdict'] == 'verified' for r in conf)}, stopped {sum(r['detail']['verdict'] != 'verified' for r in conf)}")
print(f"\nmedian time per question: {sorted(r['ms'] for r in results)[len(results) // 2]:.0f} ms")
