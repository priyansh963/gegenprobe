"""Write data/claims_<split>.jsonl: labelled sentences with heading and the line above."""
import json
from collections import Counter

from gegenprobe.claims import build_examples

for split in ("train", "tune", "test"):
    examples, missed = build_examples(split)
    with open(f"data/claims_{split}.jsonl", "w") as out:
        for example in examples:
            out.write(json.dumps(example) + "\n")
    print(f"{split:6}{len(examples):5} sentences, {missed} key statements not matched,",
          dict(Counter(e["status"] for e in examples)), dict(Counter(e["subject"] for e in examples)))
