"""Build the router's training and selection sets (data/router_train.jsonl, data/router_select.jsonl).

Sources: the 183 tune queries (style exact and value -> exact, paraphrase -> meaning), and datasets/router_questions.csv,
written by Claude: 39-40 questions each of exact, meaning, time and relation. Tune queries that share the same
correct passages (an exact query and its paraphrase) always land in the same set, so the model cannot learn a topic. About 30% of
each kind goes to selection. The final 50 test queries are written later and are not in these files.
"""
import csv
import json
import random
from collections import Counter, defaultdict

SEED, HOLD = 7, 0.3
rng = random.Random(SEED)
tune = json.load(open("data/tune_queries.json"))
fixed = {"exact": "exact", "value": "exact", "paraphrase": "meaning"}
seen = {q["text"].lower() for q in tune}

rows = []
groups = defaultdict(list)
for i, q in enumerate(tune):
    groups[tuple(sorted(q["relevant"]))].append({"text": q["text"], "label": fixed[q["style"]], "source": "tune", "qid": i})
for rows_in_group in groups.values():
    rows.append(rows_in_group)
extra = list(csv.DictReader(open("datasets/router_questions.csv")))
dropped = [r["text"] for r in extra if r["text"].lower() in seen]
for r in extra:
    if r["text"].lower() not in seen:
        rows.append([{"text": r["text"], "label": r["label"], "source": "new", "qid": None}])
print(f"dropped {len(dropped)} new questions that repeat a tune query: {dropped}")

by_label = defaultdict(list)
for group in rows:
    by_label[Counter(r["label"] for r in group).most_common(1)[0][0]].append(group)
train, select = [], []
for label, groups_of_label in sorted(by_label.items()):
    rng.shuffle(groups_of_label)
    cut = round(len(groups_of_label) * HOLD)
    select += [r for g in groups_of_label[:cut] for r in g]
    train += [r for g in groups_of_label[cut:] for r in g]
for name, part in (("train", train), ("select", select)):
    with open(f"data/router_{name}.jsonl", "w") as f:
        for r in part:
            f.write(json.dumps(r) + "\n")
    print(name, len(part), dict(Counter(r["label"] for r in part)), dict(Counter(r["source"] for r in part)))
