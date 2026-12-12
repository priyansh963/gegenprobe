"""Write the varied-wording training sentences.

data/phrases_train.jsonl   trained on
data/phrases_select.jsonl  wordings the model never trains on; used only to pick the best epoch
"""
import json
from collections import Counter

from gegenprobe import phrasing

train, select = phrasing.split_by_template(phrasing.build_phrases())
for name, rows, prefix in (("train", train, "T"), ("select", select, "S")):
    with open(f"data/phrases_{name}.jsonl", "w") as out:
        for number, row in enumerate(rows, 1):
            out.write(json.dumps({"id": f"{prefix}{number:04}", **row}) + "\n")
    print(f"{name}: {len(rows)} sentences")
    for field in ("status", "subject", "time"):
        print("  ", field, dict(Counter(r[field] for r in rows)))
