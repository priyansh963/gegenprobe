"""Compare the three ways of reading a claim: rules, the ready-made model, the fine-tuned model.

    python scripts/compare_status.py tune
    python scripts/compare_status.py hard
    python scripts/compare_status.py blind --final    (once, at the very end)
    python scripts/compare_status.py test --final     (once, at the very end)
"""
import argparse
import json
from collections import defaultdict

from gegenprobe import claims, metrics, status_models

parser = argparse.ArgumentParser()
parser.add_argument("split", choices=["tune", "hard", "blind", "test"])
parser.add_argument("--final", action="store_true", help="required for the test split")
parser.add_argument("--folder", default="data/models/status_bge")
parser.add_argument("--tag", default="", help="added to the saved file name, e.g. s42")
parser.add_argument("--skip-ready", action="store_true")
args = parser.parse_args()
if args.split in ("test", "blind") and not args.final:
    raise SystemExit("The test and blind sets are for the final numbers only. Add --final when you really mean it.")

if args.split in ("hard", "blind"):
    examples, reviewed = claims.load_hard_set("datasets/blind_claims.csv" if args.split == "blind" else "datasets/hard_claims.csv")
    print(f"{args.split} set: {len(examples)} sentences ({reviewed} marked reviewed)")
else:
    examples = [json.loads(line) for line in open(f"data/claims_{args.split}.jsonl")]
    print(f"{args.split}: {len(examples)} sentences")

predictions = {"rules": status_models.predict_rules(examples)}
if not args.skip_ready:
    predictions["ready-made"] = status_models.predict_ready_made(examples)
model, tokenizer = status_models.load_finetuned(args.folder)
predictions["fine-tuned"] = status_models.predict_finetuned(model, tokenizer, examples)

print(f"\n{'task':8}{'model':13}{'accuracy':>10}{'macro-F1':>10}   95% range of accuracy")
for task, labels in status_models.TASKS.items():
    true = [e[task] for e in examples]
    for name, predicted in predictions.items():
        if task not in predicted:
            print(f"{task:8}{name:13}{'n/a':>10}{'n/a':>10}   (this model does not read {task})")
            continue
        report = metrics.classification_report(true, predicted[task], labels)
        low, high = metrics.bootstrap_ci([float(t == p) for t, p in zip(true, predicted[task])])
        print(f"{task:8}{name:13}{report['accuracy']:>10.3f}{report['macro_f1']:>10.3f}   [{low:.3f}, {high:.3f}]")

print("\nfine-tuned minus rules, accuracy, paired (a range above 0 means really better):")
for task in status_models.TASKS:
    true = [e[task] for e in examples]
    right = {n: [float(t == p) for t, p in zip(true, predictions[n][task])] for n in ("fine-tuned", "rules")}
    mean, low, high = metrics.paired_difference(right["fine-tuned"], right["rules"])
    print(f"  {task:8}{mean:+.3f}  [{low:+.3f}, {high:+.3f}]")

if args.split in ("hard", "blind"):
    print("\nstatus accuracy by category:")
    cats = sorted({e["category"] for e in examples})
    print(f"{'':20}" + "".join(f"{n:>12}" for n in predictions if "status" in predictions[n]))
    for cat in cats + ["ALL"]:
        idx = [i for i, e in enumerate(examples) if cat == "ALL" or e["category"] == cat]
        row = "".join(f"{sum(predictions[n]['status'][i] == examples[i]['status'] for i in idx) / len(idx):>12.0%}"
                      for n in predictions if "status" in predictions[n])
        print(f"{cat:20}{row}")

json.dump({"examples": [e["id"] for e in examples], "predictions": predictions},
          open(f"runs/status_{args.split}{'_' + args.tag if args.tag else ''}.json", "w"))
print(f"\nsaved runs/status_{args.split}{'_' + args.tag if args.tag else ''}.json")
