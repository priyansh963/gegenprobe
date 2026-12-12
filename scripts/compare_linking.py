"""Score the three concept linkers: dictionary, MedEmbed (meaning) and hybrid.

    python scripts/compare_linking.py

Letters: the tune patients' sentences, answer = the key's concept (mapped to our concept names).
Hard set: datasets/hard_links.csv. The 'dev' half chooses the MedEmbed cut-off, the 'test' half is scored once.
"""
import csv
import json

from gegenprobe import concepts, dense, metrics

letters = [json.loads(line) for line in open("data/claims_tune.jsonl")]
hard = list(csv.DictReader(open("datasets/hard_links.csv")))
for row in hard:
    row["truth"] = row["his_concept"].strip() or row["concept"]
    row["truth"] = None if row["truth"] == "none" else row["truth"]

encoder = dense.MODELS["medembed-small"]()
linker = concepts.EmbeddingLinker(encoder.queries)

letter_mentions = [concepts.mention_of(r["text"]) for r in letters]
letter_truth = [concepts.link_dictionary(r["concept"]) for r in letters]
letter_scores = linker.scores(letter_mentions)
hard_scores = linker.scores([r["mention"] for r in hard])


def dictionary(text):
    return concepts.link_dictionary(text)


def predictions(texts, scores, tau):
    meaning = [concept if score >= tau else None for concept, score in scores]
    return {"dictionary": [dictionary(t) for t in texts],
            "MedEmbed": meaning,
            "hybrid": [concepts.link_hybrid(t, m) for t, m in zip(texts, meaning)]}


# choose the cut-off on the dev half of the hard set only
dev = [i for i, r in enumerate(hard) if r["split"] == "dev"]
best_tau, best_score = 0.0, -1.0
for tau in [x / 100 for x in range(40, 96, 1)]:
    got = predictions([hard[i]["mention"] for i in dev], [hard_scores[i] for i in dev], tau)["hybrid"]
    score = sum(g == hard[i]["truth"] for g, i in zip(got, dev)) / len(dev)
    if score > best_score:
        best_tau, best_score = tau, score
print(f"cut-off chosen on the dev half (hybrid accuracy {best_score:.2f}): {best_tau:.2f}\n")

test = [i for i, r in enumerate(hard) if r["split"] == "test"]
sets = {
    "letters (tune patients)": (letter_mentions, letter_truth, letter_scores, list(range(len(letters))), [r["text"] for r in letters]),
    "hard set, test half": ([hard[i]["mention"] for i in test], [hard[i]["truth"] for i in test], [hard_scores[i] for i in test], test,
                            [hard[i]["mention"] for i in test]),
}
print(f"{'set':26}{'method':12}{'accuracy':>9}   95% range")
saved = {"tau": best_tau}
for name, (mentions, truth, scores, _, texts) in sets.items():
    got = predictions(texts if name.startswith("hard") else texts, scores, best_tau)
    saved[name] = {"truth": truth, "mentions": texts, **got}
    for method, predicted in got.items():
        right = [float(p == t) for p, t in zip(predicted, truth)]
        low, high = metrics.bootstrap_ci(right)
        print(f"{name:26}{method:12}{sum(right) / len(right):>9.3f}   [{low:.3f}, {high:.3f}]")
    if name.startswith("hard"):
        for method, predicted in got.items():
            real = [p == t for p, t in zip(predicted, truth) if t is not None]
            none = [p is None for p, t in zip(predicted, truth) if t is None]
            print(f"{'':26}{method:12} real concepts found {sum(real)}/{len(real)}; unknown ones correctly left unlinked {sum(none)}/{len(none)}")
        print("\nmisses on the hard test half:")
        for method, predicted in got.items():
            for text, p, t in zip(texts, predicted, truth):
                if p != t:
                    print(f"  {method:11} '{text}' -> {p}   (should be {t})")
json.dump(saved, open("runs/linking_compare.json", "w"), indent=1)
print("\nsaved runs/linking_compare.json")
