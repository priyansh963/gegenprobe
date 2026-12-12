"""Fine-tune the pair model: letters pairs (train patients) + many-wording pairs. The best epoch is chosen on the tune
letters pairs plus the held-out-frame pairs. The hard pairs (datasets/hard_pairs.csv) and the test split are never used here.

    python scripts/make_pair_data.py        (once)
    python scripts/train_pairs.py [--epochs 6] [--seed 42] [--folder data/models/pairs_bge_s42] [--no-phrases]
"""
import argparse
import json

from gegenprobe import pair_model

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-phrases", action="store_true", help="letters pairs only (ablation)")
parser.add_argument("--folder", default="data/models/pairs_bge_s42")
args = parser.parse_args()

read = lambda p: [json.loads(l) for l in open(p)]
train = read("data/pairs_train.jsonl") + ([] if args.no_phrases else read("data/pair_phrases_train.jsonl"))
tune = read("data/pairs_tune.jsonl") + read("data/pair_phrases_select.jsonl")
print(f"{len(train)} training pairs, {len(tune)} selection pairs, seed {args.seed}")
model, tokenizer, history = pair_model.train(train, tune, epochs=args.epochs, lr=args.lr, seed=args.seed)
pair_model.save(model, tokenizer, args.folder, history)
print("saved to", args.folder)
