"""How good is the checker (checker.py)? No language model needed: it re-reads the answers saved by eval_chat.py.

  python scripts/eval_checker.py [--run runs/three_way_run1.json]

  A. real answers: which of the model's own wrong answers get a warning, and how often a right answer gets one
  B. planted mistakes: right answers are spoiled on purpose (an unrecorded medicine added, one list entry removed, yes and no
     swapped, a made-up dose) and we count how many are caught
"Problem" warnings count here; "the letters disagree" notes are about the letters, not about the answer.
The checker was written after looking at these answers, so A is not an independent test. B tests the mechanism only:
the mistakes are built from the same records the checker reads.
"""
import argparse
import json

from gegenprobe import checker, concepts

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="runs/three_way_run1.json")
parser.add_argument("--arm", default="rag-all")
args = parser.parse_args()

saved = json.load(open("runs/ledger_test_model_dictionary.json"))
claims = [json.loads(l) for l in open("data/claims_test.jsonl")]
answers = [r for r in json.load(open(args.run))["results"] if r["arm"] == args.arm]


def problems(r, verdict=None, items=None, text=None):
    mine = [c for c in claims if c["patient"] == r["patient"]]
    return checker.check(saved, r["patient"], r["question"], verdict or r["verdict"], r["items"] if items is None else items,
                         r["text"] if text is None else text, mine).problems


real = {"right": [0, 0], "wrong": [0, 0]}
for r in answers:
    bucket = real["right" if r["outcome"] == "correct" else "wrong"]
    bucket[0] += bool(problems(r))
    bucket[1] += 1

planted: dict = {}


def plant(name, r, **change):
    before = set(problems(r))
    caught = bool(set(problems(r, **change)) - before)
    got = planted.setdefault(name, [0, 0])
    got[0] += caught
    got[1] += 1


for r in (x for x in answers if x["outcome"] == "correct"):
    recorded = {row["concept"] for row in saved["ledger"] if row["patient"] == r["patient"]}
    spare = next(c for c in ("warfarin", "digoxin", "prasugrel", "verapamil") if c not in recorded and c not in r["question"].lower())
    plant("unrecorded medicine added", r, items=r["items"] + [spare])
    plant("made-up dose", r, text=r["text"] + " Dose 777 mg.")
    if r["verdict"] in ("yes", "no"):
        flipped = "no" if r["verdict"] == "yes" else "yes"                # a model saying "no" would list nothing
        plant("yes and no swapped", r, verdict=flipped, items=[] if flipped == "no" else r["items"])
    if r["verdict"] == "list":
        known = [i for i in r["items"] if concepts.link_dictionary(i)]
        if len(known) > 1:
            plant("one list entry removed", r, items=known[1:])

noted = [r["id"] for r in answers if r["outcome"] != "correct" and checker.check(
    saved, r["patient"], r["question"], r["verdict"], r["items"], r["text"], [c for c in claims if c["patient"] == r["patient"]]).conflicts]
out = {"wrong_answers_with_a_conflict_note": noted, "run": args.run, "arm": args.arm, "answers": len(answers),
       "real": {"wrong answers warned": real["wrong"], "right answers warned": real["right"]}, "planted": planted}
json.dump(out, open("runs/checker_eval.json", "w"), indent=1)
print(f"A. {args.arm} answers from {args.run}")
print(f"   wrong answers that got a warning: {real['wrong'][0]}/{real['wrong'][1]}")
print(f"   right answers that got a warning: {real['right'][0]}/{real['right'][1]}  (false alarms)")
print(f"   wrong answers that at least got a 'letters disagree' note: {noted}")
print("B. planted mistakes caught")
for name, (caught, n) in planted.items():
    print(f"   {name:28}{caught}/{n}")
for r in answers:
    for p in problems(r):
        print(f"   [{r['id']} {r['outcome']}] {p[:150]}")
