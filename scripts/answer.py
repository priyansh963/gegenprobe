"""Ask one question about one patient and watch it travel: topic -> pairs -> three readers -> answer -> verifier.

    python scripts/answer.py P01 "does the patient have epilepsy?"            (stage log on)
    python scripts/answer.py P01 "any allergy conflicts?" --quiet              (answers only)
    options: --split tune  --ledger runs/ledger_tune_model_dictionary.json  --no-pair  --no-nli

The ledger file is the one built from OUR status reader's labels (build_ledger.py tune --labels model), not the key's.
Lab questions are not answered: a new lab reading is expected to differ (see ledger.py).
Needs the models, so run it on the Mac.
"""
import argparse
import json
from pathlib import Path

from gegenprobe import concepts, docmeta, nli_model, pair_model, pipeline, status_models
from gegenprobe.loading import load_document

parser = argparse.ArgumentParser()
parser.add_argument("patient")
parser.add_argument("question")
parser.add_argument("--split", default="tune", choices=["train", "tune"])
parser.add_argument("--ledger", default=None)
parser.add_argument("--status", default="data/models/status_bge_v2_s42")
parser.add_argument("--pairs", default="data/models/pairs_bge_s42")
parser.add_argument("--no-pair", action="store_true")
parser.add_argument("--no-nli", action="store_true")
parser.add_argument("--quiet", action="store_true")
args = parser.parse_args()
say = (lambda *a: None) if args.quiet else print

path = args.ledger or f"runs/ledger_{args.split}_model_dictionary.json"
saved = json.load(open(path))
rows = {r["id"]: r for r in saved["ledger"]}
claims = {r["id"]: r for r in map(json.loads, open(f"data/claims_{args.split}.jsonl"))}

say(f"STAGE 1  question: {args.question!r}   patient: {args.patient}")
allergy = "allerg" in args.question.lower()
concept = None if allergy else concepts.link_dictionary(args.question)
say(f"STAGE 2  topic read from the question: {'all allergies' if allergy else concept}")
if concept is None and not allergy:
    known = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == args.patient and r["topic"] != "lab"})
    raise SystemExit(f"No topic found in the question. Topics in {args.patient}'s letters: {', '.join(known)}")

selected = pipeline.select_pairs(saved, args.patient, concept, allergy)
pairs = [pipeline.to_pair(p, rows, claims) for p in selected]
say(f"STAGE 3  candidate pairs for this patient and topic: {len(pairs)} (claims from different letters that do not say the same)")
if not pairs:
    mentions = [r for r in saved["ledger"] if r["patient"] == args.patient and (allergy and r["topic"] == "allergy" or r["concept"] == concept)]
    print(f"No differing claims. The letters mention this topic {len(mentions)} time(s) and agree.")
    print("\n=== ANSWER ===")
    for line in pipeline.summarise(pipeline.topic_claims(saved, args.patient, concept, allergy), []):
        print(line)
    raise SystemExit

key = json.loads(next(p for p in Path("data/key").glob(f"{args.patient}.json")).read_text())
texts = {d["file"]: "\n".join(x.text for x in load_document(Path("data/corpus") / args.patient / d["file"])) for d in key["documents"]}
resolved = docmeta.resolve_patient(texts)
evidence = {"text": texts, "meta": {d["file"]: {"date": resolved[d["file"]]["date"], "origin": d["origin"]} for d in key["documents"]},
            "claims": claims}

status_model, status_tok = status_models.load_finetuned(args.status)
def read(items):
    out = status_models.predict_finetuned(status_model, status_tok, items)
    return list(zip(out["status"], out["subject"]))
pair_net, pair_tok = pair_model.load(args.pairs)
nli, nli_tok, nli_names = nli_model.load()
pair_reader = lambda ps: pair_model.predict(pair_net, pair_tok, ps)
nli_reader = lambda ps: nli_model.predict(nli, nli_tok, nli_names, ps)

records = pipeline.answer_pairs(pairs, read, pair_reader, nli_reader, evidence, not args.no_pair, not args.no_nli)
for n, r in enumerate(records, 1):
    a, b, f = r["pair"]["a"], r["pair"]["b"], r["fields"]
    say(f"\n--- pair {n}: differ in {', '.join(r['pair']['differs'])}")
    say(f"STAGE 4  A  {pipeline.context_of(a) or '-'}: {a['text']!r}  ({a['file']}, {a['date']}, {a['origin']})")
    say(f"         B  {pipeline.context_of(b) or '-'}: {b['text']!r}  ({b['file']}, {b['date']}, {b['origin']})")
    say(f"STAGE 5  rules reader   A: {f[0]['status']}/{f[0]['subject']} {f[0]['value'] or '-'}   B: {f[1]['status']}/{f[1]['subject']} {f[1]['value'] or '-'}  -> {r['answer']}")
    say(f"         pair model     -> {r['pair_model']}")
    top = max(r["nli"], key=r["nli"].get)
    say(f"         NLI            -> {top} ({r['nli'][top]:.2f}), read plainly as {r['nli_reading']}")
    c = r["check"]
    say(f"STAGE 6  verifier       -> {c['verdict']}" + "".join(f"\n           evidence: {p}" for p in c["evidence"]) + "".join(f"\n           readers: {p}" for p in c["readers"]))
    shown = c["verdict"] == "verified"
    headline = r["answer"].upper() if shown else f"SENT TO A HUMAN ({c['verdict']}; the rules reader said: {r['answer']})"
    print(f"\n[{r['pair']['patient']}] {headline}")
    print(f"   earlier: {pipeline.context_of(a) or '-'}: {a['text']!r}  [{a['file']}, {a['date']}, {a['origin']}]")
    print(f"   later:   {pipeline.context_of(b) or '-'}: {b['text']!r}  [{b['file']}, {b['date']}, {b['origin']}]")

print("\n=== ANSWER ===")
for line in pipeline.summarise(pipeline.topic_claims(saved, args.patient, concept, allergy), records):
    print(line)
