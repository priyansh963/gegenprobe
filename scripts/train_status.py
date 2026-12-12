"""Fine-tune the small status/subject/time model. Uses the train letters plus the varied phrasing.
The tune split picks the best epoch. The test split is never touched here.

    python scripts/make_claims_data.py && python scripts/make_phrases.py   (once)
    python scripts/train_status.py [--epochs 5] [--lr 5e-5] [--seed 42] [--folder data/models/status_bge_s42]
"""
import argparse
import json
import time

from gegenprobe import status_models

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--no-phrases", action="store_true", help="train on the letters only (for the ablation)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--folder", default="data/models/status_bge")
args = parser.parse_args()


def read(path):
    return [json.loads(line) for line in open(path)]


train = read("data/claims_train.jsonl")
if not args.no_phrases:
    train += read("data/phrases_train.jsonl")
# The best epoch is chosen on the tune letters PLUS wordings never trained on. The letters alone are too easy:
# every epoch scores 100% there, so they cannot tell a trained model from an untrained one.
tune = read("data/claims_tune.jsonl") + read("data/phrases_select.jsonl")
print(f"{len(train)} training sentences, {len(tune)} selection sentences, {args.epochs} epochs, seed {args.seed}")
start = time.time()
model, tokenizer, history = status_models.train(train, tune, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
print(f"training took {time.time() - start:.0f} s")
status_models.save_finetuned(model, tokenizer, args.folder, history)
print("saved to", args.folder)
