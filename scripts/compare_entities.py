"""Rules vs fine-tuned tagger, on entities and relations. Saves runs/entities_compare<tag>.json.

    python scripts/compare_entities.py [--folder data/models/ner_bge_s42] [--tag ""]

Sets: tune letters (easy, same shapes as training) and the hard set (datasets/hard_entities.txt, new wordings,
words the dictionary does not know). Gold for the letters comes from how they were built; gold for the hard set
was marked by hand by Claude (not independently checked). Relations are paired from entities the same way for both readers.
"""
import argparse
import json

from gegenprobe import entities, ner_model

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="data/models/ner_bge_s42")
parser.add_argument("--tag", default="")
parser.add_argument("--errors", action="store_true", help="print every sentence where a reader differs from the gold spans")
args = parser.parse_args()

rows = [json.loads(l) for l in open("data/claims_tune.jsonl")]
letters = {"texts": [r["text"] for r in rows], "gold": [entities.gold_entities(r) for r in rows],
           "ctx": [f"{r['lead']} {r['heading']}" for r in rows]}
hard_items = [entities.parse_markup(l.strip()) for l in open("datasets/hard_entities.txt") if l.strip()]
hard = {"texts": [t for t, _ in hard_items], "gold": [s for _, s in hard_items], "ctx": [""] * len(hard_items)}

model, tokenizer = ner_model.load(args.folder)
out = {}
for name, data in (("letters", letters), ("hard", hard)):
    rule_pred = [entities.extract_rules(t) for t in data["texts"]]
    model_pred = ner_model.predict(model, tokenizer, data["texts"])
    readers = {"rules": rule_pred, "fine-tuned": model_pred,
               "hybrid": [entities.combine(r, m) for r, m in zip(rule_pred, model_pred)]}
    gold_rel = [entities.pair_relations(t, g, c) for t, g, c in zip(data["texts"], data["gold"], data["ctx"])]
    out[name] = {}
    print(f"\n=== {name} ({len(data['texts'])} sentences) ===")
    for reader, pred in readers.items():
        ent = entities.score_entities(data["gold"], pred)
        rel = entities.score_relations(gold_rel, [entities.pair_relations(t, p, c) for t, p, c in zip(data["texts"], pred, data["ctx"])])
        import random
        rng = random.Random(0)
        n = len(pred)
        f1s = sorted(entities.score_entities([data["gold"][i] for i in idx], [pred[i] for i in idx])["ALL"]["f1"]
                     for idx in ([rng.randrange(n) for _ in range(n)] for _ in range(500)))
        low, high = f1s[12], f1s[487]   # 95% range over sentences
        if args.errors and name == "hard":
            for t, g, p in zip(data["texts"], data["gold"], pred):
                if set(g) != set(p):
                    show = lambda sp: sorted((t[a:b], k) for a, b, k in sp)
                    print(f"   [{reader}] {t}\n       missed: {[x for x in show(g) if x not in show(p)]}\n       wrong:  {[x for x in show(p) if x not in show(g)]}")
        out[name][reader] = {"entities": ent, "relations": rel, "f1_range": [low, high]}
        print(f"{reader:11} entity F1 {ent['ALL']['f1']:.3f}" + (f" [{low:.3f}, {high:.3f}]" if low is not None else "")
              + f"   relation F1 {rel['ALL']['f1']:.3f}")
        print("   per type:", "  ".join(f"{k} {v['f1']:.2f}" for k, v in ent.items() if k != "ALL" and v["gold"]))
        print("   relations:", "  ".join(f"{k} {v['f1']:.2f}" for k, v in rel.items() if k != "ALL" and v["gold"]))
json.dump(out, open(f"runs/entities_compare{args.tag}.json", "w"), indent=1)
