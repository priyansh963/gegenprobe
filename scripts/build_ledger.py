"""Build the claim ledger for one split and check the candidate pairs against the planted differences in the key.

    python scripts/build_ledger.py tune --labels key                       (no model needed; the best case)
    python scripts/build_ledger.py tune --labels model --folder data/models/status_bge_v2_s42   (our reader's own labels)
    add --linker hybrid to link concepts by meaning too (needs MedEmbed)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from gegenprobe import concepts, docmeta, ledger as ledger_mod
from gegenprobe.loading import load_document

parser = argparse.ArgumentParser()
parser.add_argument("split", choices=["train", "tune", "test"])
parser.add_argument("--labels", choices=["key", "model"], default="key")
parser.add_argument("--folder", default="data/models/status_bge_v2_s42")
parser.add_argument("--linker", choices=["dictionary", "hybrid"], default="dictionary")
parser.add_argument("--final", action="store_true", help="required for the test split")
args = parser.parse_args()
if args.split == "test" and not args.final:
    raise SystemExit("The test split is for the final numbers. Add --final when you really mean it.")

rows = [json.loads(line) for line in open(f"data/claims_{args.split}.jsonl")]
if args.labels == "model":
    from gegenprobe import status_models
    model, tokenizer = status_models.load_finetuned(args.folder)
    predicted = status_models.predict_finetuned(model, tokenizer, rows)
    for task in ("status", "subject", "time"):
        for row, label in zip(rows, predicted[task]):
            row[task] = label

kind_of = {name: kind for name, (kind, _) in concepts.CONCEPTS.items()}
found = [concepts.link_dictionary(r["text"]) for r in rows]
if args.linker == "hybrid":
    from gegenprobe import dense
    linker = concepts.EmbeddingLinker(dense.MODELS["medembed-small"]().queries, threshold=float(json.load(open("runs/linking_compare.json"))["tau"]))
    meaning = linker.link([concepts.mention_of(r["text"]) for r in rows])
    found = [concepts.link_hybrid(r["text"], m) for r, m in zip(rows, meaning)]

meta, keys = {}, {}
for key_path in sorted(Path("data/key").glob("P*.json")):
    key = json.loads(key_path.read_text())
    if key["split"] != args.split:
        continue
    keys[key["patient"]] = key
    texts = {d["file"]: "\n".join(p.text for p in load_document(Path("data/corpus") / key["patient"] / d["file"]))
             for d in key["documents"]}
    resolved = docmeta.resolve_patient(texts)
    for d in key["documents"]:
        meta[d["file"]] = {"date": resolved[d["file"]]["date"], "origin": d["origin"]}

ledger = ledger_mod.build_ledger(rows, found, kind_of, meta)
pairs = ledger_mod.candidate_pairs(ledger)
print(f"{len(rows)} sentences -> {len(ledger)} ledger rows ({len(rows) - len(ledger)} had no concept), {len(pairs)} candidate pairs")

pair_ids = {frozenset((p["first"], p["second"])): p for p in pairs}
planted = [(plant["type"], frozenset(plant["statements"])) for key in keys.values() for plant in key["plants"]]
print(f"\nplanted differences found among the candidates (labels from {args.labels}, linker {args.linker}):")
by_type = Counter(t for t, _ in planted)
hit = Counter(t for t, ids in planted if ids in pair_ids)
for kind in by_type:
    print(f"  {kind:24} {hit[kind]}/{by_type[kind]}")
print(f"  {'all':24} {sum(hit.values())}/{len(planted)}")
for kind, ids in planted:
    if ids not in pair_ids:
        print("  missed:", kind, sorted(ids))
extra = len(pairs) - sum(hit.values())
print(f"\n{extra} other candidate pairs (not planted). Their causes:")
print("  ", dict(Counter("+".join(p["differs"]) for p in pairs if frozenset((p["first"], p["second"])) not in {i for _, i in planted})))
out = f"runs/ledger_{args.split}_{args.labels}_{args.linker}.json"
json.dump({"ledger": ledger, "pairs": pairs}, open(out, "w"), indent=1)
print("saved", out)
