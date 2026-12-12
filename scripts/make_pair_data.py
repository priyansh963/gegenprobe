"""Write the pair data.

    python scripts/make_pair_data.py

data/pairs_train.jsonl, data/pairs_tune.jsonl   the ledger's candidate pairs with labels (planted, inherited or policy)
data/pair_phrases_train.jsonl, pair_phrases_select.jsonl   many-wording pairs (held-out frames select the best epoch)
Needs runs/ledger_train_key_dictionary.json and ..._tune_...: python scripts/build_ledger.py train --labels key (and tune).
The test split is not written here.
"""
import json
from collections import Counter

from gegenprobe import pair_phrasing, reasons

for split in ("train", "tune"):
    pairs = reasons.label_ledger_pairs(split)
    with open(f"data/pairs_{split}.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(split, len(pairs), dict(Counter(p["label"] for p in pairs)), dict(Counter(p["source"] for p in pairs)))
train, held = pair_phrasing.build()
for name, rows in (("train", train), ("select", held)):
    with open(f"data/pair_phrases_{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("pair phrases", name, len(rows), dict(Counter(r["label"] for r in rows)))
