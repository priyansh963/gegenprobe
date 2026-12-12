"""Write data/phrases_train.jsonl: varied-wording training sentences (templates, exact labels)."""
import json
from collections import Counter

from gegenprobe import phrasing

rows = phrasing.build_phrases()
with open("data/phrases_train.jsonl", "w") as out:
    for number, row in enumerate(rows, 1):
        out.write(json.dumps({"id": f"T{number:04}", **row}) + "\n")
print(len(rows), "sentences")
for field in ("status", "subject", "time"):
    print(field, dict(Counter(r[field] for r in rows)))
