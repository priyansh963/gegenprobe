"""Fine-tune the entity tagger.
Training data: train letters (gold spans from how the letters are built) + varied wordings (ner_phrasing, minus held-out frames).
Epoch choice: tune letters + the held-out frames. The hard set (datasets/hard_entities.txt) is never used here.

    python scripts/train_ner.py [--epochs 6] [--seed 42] [--folder data/models/ner_bge_s42] [--no-phrases]
"""
import argparse
import json

from gegenprobe import entities, ner_model, ner_phrasing

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-phrases", action="store_true")
parser.add_argument("--folder", default="data/models/ner_bge_s42")
args = parser.parse_args()

read = lambda p: [json.loads(l) for l in open(p)]
letters = lambda p: [{"text": r["text"], "spans": entities.gold_entities(r)} for r in read(p)]
frames_train, frames_held = ner_phrasing.split_by_frame(ner_phrasing.build())
train = letters("data/claims_train.jsonl") + ([] if args.no_phrases else frames_train)
tune = letters("data/claims_tune.jsonl") + frames_held
print(f"{len(train)} training sentences, {len(tune)} selection sentences, seed {args.seed}")
model, tokenizer, history = ner_model.train(train, tune, epochs=args.epochs, lr=args.lr, seed=args.seed)
ner_model.save(model, tokenizer, args.folder, history)
print("saved to", args.folder)
