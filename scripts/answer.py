"""Ask one question about one patient and watch it travel: router -> topic -> filters -> pairs -> three readers -> verifier -> answer.

    python scripts/answer.py P01 "does the patient have essential hypertension?"
    python scripts/answer.py P01 "pill for high blood pressure"            (router says meaning: topic found by dense search)
    python scripts/answer.py P01 "allergies recorded before 2024"          (time words become a date filter)
    python scripts/answer.py P01 "does the brother have high blood pressure"   (a named relative becomes a filter)
    options: --quiet  --no-router  --no-pair  --no-nli  --split tune  --ledger runs/ledger_tune_model_dictionary.json

What each kind of question does:
  The router (router_model) names one of exact / meaning / time / relation. It decides HOW the topic is found when the dictionary
  has no match: exact, time, relation -> BM25 over the patient's claims; meaning -> dense MedEmbed. The dictionary always goes first,
  because it is precise (MedEmbed makes false links of unknown things).
  Filters follow the words of the question, not the router: a date window ('before 2024', 'in March 2025', 'latest') or a named
  relative ('brother'). When the router says time or relation and no date or relative is found, the question is still answered and the
  log says no filter was applied.
  Lab topics are not answered (a new reading is expected to differ). Needs the models, so run it on the Mac.
"""
import argparse
import json

from gegenprobe import readers
from gegenprobe.ask import Asker

parser = argparse.ArgumentParser()
parser.add_argument("patient")
parser.add_argument("question")
parser.add_argument("--split", default="tune", choices=["train", "tune"])
parser.add_argument("--ledger", default=None)
parser.add_argument("--status", default="data/models/status_bge_v2_s42")
parser.add_argument("--pairs", default="data/models/pairs_bge_s42")
parser.add_argument("--router", default="data/models/router_bge_s42")
parser.add_argument("--no-router", action="store_true")
parser.add_argument("--no-pair", action="store_true")
parser.add_argument("--no-nli", action="store_true")
parser.add_argument("--quiet", action="store_true")
parser.add_argument("--plan", action="store_true", help="try a multi-step plan even if the router did not say multi-step")
args = parser.parse_args()
say = (lambda *a: None) if args.quiet else print

saved = json.load(open(args.ledger or f"runs/ledger_{args.split}_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open(f"data/claims_{args.split}.jsonl"))}

router = None
if not args.no_router:
    from gegenprobe import router_model
    net, tok = router_model.load(args.router)
    router = lambda question: router_model.predict_proba(net, tok, [question])[0]

# the models for pair answers are loaded only when a pair needs them (one load, shared by every topic of a plan)
asker = Asker(saved, claims, readers.make(args.status, args.pairs), router=router, use_pair=not args.no_pair, use_nli=not args.no_nli,
              log=say, show=print)
asker.ask(args.patient, args.question, force_plan=args.plan)
