"""Test the planner against answers taken from the KEY (the generator's own record of every letter), not from our extraction.

Usage: python scripts/eval_planner.py        (no model needed; the conflict checks are not part of this run)
Questions are generated from the key of the tune patients (seed 5). Three kinds are scored here:
  anchored  'What medicines were noted {when|after|before} the {condition} was first recorded?'
            gold: the date of the first letter in the key that records it, and the medicines in the key's letters inside that window
  relative  'Does the {relative}'s {condition} match the patient's?'  /  'Does the {relative} have {condition} like the patient?'
            gold: does the patient have it, does that relative have it (from the key)
  class     'Are the {drug class} consistent across the letters?'
            gold: the drugs of that class the key lists for the patient
Plan accuracy = the right kind of plan with the right slots. Result accuracy = the executed answer equals the gold.
Baseline: the single-step system (dictionary link of the question, one topic, no plan).
The overview questions need the conflict check (models) and are scored by scripts/answer.py runs on the Mac.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from gegenprobe import concepts, metrics, pipeline, planner

SEED = 5
rng = random.Random(SEED)
saved = json.load(open("runs/ledger_tune_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open("data/claims_tune.jsonl"))}
keys = {}
for f in sorted(Path("data/key").glob("P*.json")):
    k = json.loads(f.read_text())
    if k["split"] == "tune":
        keys[k["patient"]] = k


def canon(concept):
    """The key sometimes uses a long name ('acute st segment elevation myocardial infarction'); our dictionary maps it to ours."""
    return concepts.link_dictionary(concept) or concept


def stmts(patient):
    out = []
    for d in keys[patient]["documents"]:
        for s in d["statements"]:
            c = canon(s["concept"])
            if c in concepts.CONCEPTS:
                out.append({**s, "concept": c, "date": d["date"], "file": d["file"]})
    return out


def name_for(concept):
    names = [n for n in concepts.names_of(concept) if len(n) > 3 and " " in n or len(n) > 6]
    return rng.choice(names or [concept])


cases = []
# ---- anchored
for patient in keys:
    S = stmts(patient)
    for concept in sorted({s["concept"] for s in S if s["kind"] == "condition" and s["status"] == "present" and s["subject"] == "patient"}):
        anchor_docs = sorted(s["date"] for s in S if s["concept"] == concept and s["kind"] == "condition" and s["status"] == "present" and s["subject"] == "patient")
        anchor = anchor_docs[0]
        # a letter with no date cannot be placed before or after anything, so it is left out of the gold (the system drops it too)
        meds = [s for s in S if s["kind"] == "medicine" and s["status"] == "present" and s["subject"] == "patient" and s["date"]]
        for relation in ("when", "after", "before"):
            if relation == "when":
                dates = [s["date"] for s in meds if s["date"] <= anchor]
                window = {s["concept"] for s in meds if dates and s["date"] == max(dates)}
            elif relation == "after":
                window = {s["concept"] for s in meds if s["date"] > anchor}
            else:
                window = {s["concept"] for s in meds if s["date"] < anchor}
            nm = name_for(concept)
            cases.append({"type": "anchored", "patient": patient, "relation": relation, "anchor": concept, "anchor_date": anchor, "gold": sorted(window),
                          "question": f"What medicines were noted {relation} the {nm} was first recorded?"})
# ---- relative
for patient in keys:
    S = stmts(patient)
    own = {s["concept"] for s in S if s["subject"] == "patient" and s["status"] == "present" and s["kind"] == "condition"}
    fam = {(s["subject"], canon(s["concept"])) for s in S if s["kind"] == "family"}
    for relative, concept in sorted(fam):
        if concepts.link_dictionary(concept) is None:
            continue
        nm = name_for(concept)
        cases.append({"type": "relative", "patient": patient, "gold": {"own": concept in own, "relative": True},
                      "question": f"Does the {relative}'s {nm} match the patient's?", "topic": concept})
    relatives = sorted({r for r, _ in fam})
    for concept in sorted(own):
        if relatives and not any(c == concept for _, c in fam):
            relative = rng.choice(relatives)
            cases.append({"type": "relative", "patient": patient, "gold": {"own": True, "relative": False},
                          "question": f"Does the {relative} have {name_for(concept)} like the patient?", "topic": concept})
# ---- class
for patient in keys:
    S = stmts(patient)
    present = {s["concept"] for s in S if s["kind"] == "medicine" and s["status"] == "present" and s["subject"] == "patient"}
    for cname, (phrases, members) in concepts.DRUG_CLASSES.items():
        have = sorted(present & set(members))
        if have:
            phrase = rng.choice([p for p in phrases if " " in p or p.endswith("er")] or phrases)
            cases.append({"type": "class", "patient": patient, "gold": have, "class": cname, "question": f"Are the {phrase}s consistent across the letters?"})
rng.shuffle(cases)
by_type = defaultdict(list)
for c in cases:
    by_type[c["type"]].append(c)
chosen = [c for t in ("anchored", "relative", "class") for c in by_type[t][:60]]
print(f"{len(cases)} cases could be made; scoring {len(chosen)}:", {t: len(by_type[t][:60]) for t in by_type})

# ---- score
stats = defaultdict(lambda: {"plan": [], "result": [], "baseline": []})
misses = []
for c in chosen:
    st = stats[c["type"]]
    plan = planner.make_plan(c["question"])
    plan_ok = plan is not None and plan.kind == c["type"]
    if plan_ok and c["type"] == "anchored":
        plan_ok = plan.slots["anchor"] == c["anchor"] and plan.slots["relation"] == c["relation"] and plan.slots["target"] == ("topic", "medicine")
    if plan_ok and c["type"] == "relative":
        plan_ok = plan.slots["topic"] == c["topic"]
    if plan_ok and c["type"] == "class":
        plan_ok = plan.slots["class"] == c["class"]
    st["plan"].append(float(plan_ok))
    ok = False
    if plan_ok:
        res = planner.execute(plan, saved, c["patient"], claims)
        if c["type"] == "anchored":
            got = sorted({r["concept"] for r in res.data.get("kept", []) if r["status"] == "present" and r["subject"] == "patient" and r["topic"] == "medicine"})
            ok = res.data.get("anchor_date") == c["anchor_date"] and got == c["gold"]
        elif c["type"] == "relative":
            ok = res.data == c["gold"]
        else:
            ok = sorted(res.data.get("members", [])) == c["gold"]
    st["result"].append(float(ok))
    if not ok and len(misses) < 12:
        misses.append((c["type"], c["question"], c["patient"], "plan " + ("ok" if plan_ok else f"WRONG ({plan.kind if plan else 'none'})")))
    # baseline: the single-step system answers one topic: the first concept the dictionary finds in the question
    if c["type"] == "anchored":
        linked = concepts.link_dictionary(c["question"])
        rows = pipeline.topic_claims(saved, c["patient"], linked)
        got = sorted({r["concept"] for r in rows if r["topic"] == "medicine"})
        st["baseline"].append(float(got == c["gold"]))

print(f"\n{'type':10}{'n':>4}{'plan right':>14}{'result right':>16}{'single-step baseline':>24}")
summary = {}
for t, st in stats.items():
    row = {}
    for key in ("plan", "result", "baseline"):
        if st[key]:
            low, high = metrics.bootstrap_ci(st[key])
            row[key] = {"accuracy": sum(st[key]) / len(st[key]), "range": [low, high]}
    summary[t] = {"n": len(st["plan"]), **row}
    fmt = lambda k: f"{row[k]['accuracy']:.3f} [{row[k]['range'][0]:.2f},{row[k]['range'][1]:.2f}]" if k in row else "n/a"
    print(f"{t:10}{len(st['plan']):4d}{fmt('plan'):>14}{fmt('result'):>16}{fmt('baseline'):>24}")
print("\nFirst mistakes:")
for m in misses:
    print("  ", m)
json.dump(summary, open("runs/planner_eval.json", "w"), indent=1)
