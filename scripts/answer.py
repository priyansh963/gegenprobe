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
import os
from pathlib import Path

from gegenprobe import concepts, pipeline, planner, readers
from gegenprobe.session import Session, show_records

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
rows = {r["id"]: r for r in saved["ledger"]}
claims = {r["id"]: r for r in map(json.loads, open(f"data/claims_{args.split}.jsonl"))}
say(f"STAGE 1  question: {args.question!r}   patient: {args.patient}")

# ---- 2. the router
kind = None
if not args.no_router:
    from gegenprobe import router_model
    net, tok = router_model.load(args.router)
    scores = router_model.predict_proba(net, tok, [args.question])[0]
    kind = max(scores, key=scores.get)
    say("STAGE 2  router: " + "  ".join(f"{c} {p:.2f}" for c, p in sorted(scores.items(), key=lambda kv: -kv[1])) + f"   -> {kind}")
else:
    say("STAGE 2  router: off")

# ---- the models for pair answers are loaded only when a pair needs them (one load, shared by every topic of a plan)
read, pair_reader, nli_reader = readers.make(args.status, args.pairs)
session = Session(saved, claims, args.patient, read, pair_reader, nli_reader, not args.no_pair, not args.no_nli, log=say)

# ---- 2b. a multi-step question: a typed plan, run step by step
plan = planner.make_plan(args.question) if (kind == "multi" or args.plan) else None
if kind == "multi" and plan is None:
    say("STAGE 3  router says multi-step, but no plan pattern fits: answered as one step")
if plan:
    say(f"STAGE 3  plan ({plan.kind}): " + " -> ".join(f"{st.op}" for st in plan.steps))
    for st in plan.steps:
        say(f"           {st.op}: {st.detail}")
    result = planner.execute(plan, saved, args.patient, claims, session)
    for line in result.trace:
        say(line)
    print("\n=== ANSWER ===")
    for line in result.lines:
        print(line)
    raise SystemExit(0)

# ---- 3. the topic
allergy = "allerg" in args.question.lower()
concept, how, topics = None, "", None
if allergy:
    how = "the word 'allerg' in the question"
else:
    drug_class = concepts.link_class(args.question)     # 'blood thinner' is a group of drugs: the record decides which one
    concept = None if drug_class else concepts.link_dictionary(args.question)
    how = "dictionary lookup"
    if drug_class:
        phrase, members = drug_class
        have = [c for c in members if any(r["concept"] == c and r["patient"] == args.patient and r["topic"] not in ("allergy", "lab")
                                          for r in saved["ledger"])]
        if not have:
            raise SystemExit(f"STAGE 3  topic: drug class '{phrase}' (table: {', '.join(members)})\n"
                             f"No {phrase} in {args.patient}'s letters.")
        topics, concept = have, have[0]
        how = f"drug class table: '{phrase}' -> {', '.join(have)} (the ones in {args.patient}'s letters; the table lists {', '.join(members)})"
    if concept is None:
        corpus = [r for r in saved["ledger"] if r["patient"] == args.patient and r["topic"] not in ("lab", "allergy")]
        texts = [f"{claims[r['id']]['heading']} {r['text']}" for r in corpus]
        # the meaning link looks only at topics this patient's letters actually contain (the best topic overall may be absent)
        from gegenprobe import dense
        tau = float(json.load(open("runs/linking_compare.json"))["tau"])
        linker = concepts.EmbeddingLinker(dense.MODELS["medembed-small"]().queries, threshold=tau)
        mention = concepts.mention_of(args.question)
        mine = {r["concept"] for r in saved["ledger"] if r["patient"] == args.patient and r["topic"] != "lab"}
        near = linker.top_concepts(mention, mine)
        gap = concepts.gap_of(near)
        margin = float(json.load(open("runs/link_margin.json"))["margin"]) if os.path.exists("runs/link_margin.json") else 0.0
        best_any, score_any = linker.scores([mention])[0]
        absent = f"No {best_any} in {args.patient}'s letters. " if score_any >= tau and best_any not in mine else ""

        def refuse(why):
            raise SystemExit(f"STAGE 3  topic: not sure. {absent}{why}\n"
                             f"Closest topics that {args.patient}'s letters do have: " + ", ".join(f"{c} ({v:.2f})" for c, v in near)
                             + "\nAsk again with the topic's name.")

        if kind == "meaning":
            best, score = near[0] if near else (None, 0.0)
            if score >= tau and gap >= margin:
                concept, how = best, f"meaning link (MedEmbed, {mention!r} -> {best}, similarity {score:.2f} >= {tau}, gap {gap:.2f} >= {margin}, among the patient's own topics)"
            elif score >= tau:
                refuse(f"The closest meaning ({best}, similarity {score:.2f}) is too close to the next topic (gap {gap:.2f} < {margin}).")
            else:
                refuse(f"The closest meaning ({best}, similarity {score:.2f}) is under the cut-off {tau}.")
        else:
            from gegenprobe.bm25 import BM25
            index = BM25()
            for i, t in enumerate(texts):
                index.add(i, t)
            search = lambda q, t, k: [pid for pid, score in index.search(q, k) if score > 0]
            how = "BM25 search, a guess from the best matching claims"
            concept, hits = pipeline.retrieve_topic(corpus, texts, args.question, search)
            for h in hits:
                print(f"           hit: {h['text']!r} ({h['concept']}) [{h['file']}]")   # a guessed topic is never hidden, even with --quiet
            if concept is not None:
                best, score = near[0] if near else (None, 0.0)
                guess = concept
                concept, note = pipeline.second_opinion(guess, best, score, tau, near, gap, margin)
                if concept is None:
                    refuse(f"BM25 guessed {guess!r}, but {note}.")
                how += f"; {note}"
if how != "dictionary lookup" or not args.quiet:
    print(f"STAGE 3  topic: {'all allergies' if allergy else (', '.join(topics) if topics else concept)}   (found by {how})")
if concept is None and not allergy:
    known = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == args.patient and r["topic"] != "lab"})
    raise SystemExit(f"No topic found in the question. Topics in {args.patient}'s letters: {', '.join(known)}")

for concept in (topics or [concept]):
    if topics and len(topics) > 1:
        print(f"\n##### {concept} #####")
    window = pipeline.parse_time(args.question)
    out = session.answer_topic(concept, allergy, window, pipeline.relative_words(args.question), kind)
    show_records(out["records"], say)
    print("\n=== ANSWER ===")
    for line in out["lines"]:
        print(line)
