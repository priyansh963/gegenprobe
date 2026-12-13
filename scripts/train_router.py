"""Fine-tune the router (BGE-small, four kinds of question). Best epoch is chosen on data/router_select.jsonl.

    python scripts/make_router_data.py      (once)
    python scripts/train_router.py [--epochs 8] [--seed 42] [--folder data/models/router_bge_s42]
"""
import argparse
import json

from gegenprobe import router_model

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--folder", default="data/models/router_bge_s42")
args = parser.parse_args()
read = lambda p: [json.loads(l) for l in open(p)]
train, select = read("data/router_train.jsonl"), read("data/router_select.jsonl")
print(f"{len(train)} training questions, {len(select)} selection questions, seed {args.seed}")
model, tokenizer, history = router_model.train(train, select, epochs=args.epochs, lr=args.lr, seed=args.seed)
router_model.save(model, tokenizer, args.folder, history)
print("saved to", args.folder)
