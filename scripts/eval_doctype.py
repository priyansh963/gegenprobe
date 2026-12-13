"""How well can the system tell what kind of letter a file is, from its text alone?

  python scripts/eval_doctype.py              train on the 24 train patients, score on the 8 tune patients (no model needed)
  python scripts/eval_doctype.py --final      score on the 8 test patients (once, at the end)

Variants of the test letters (the classifier is trained on full letters in every case):
  full text          the letter as it is
  no title           the title phrase removed ('Clinic note', 'Referral letter', ...), the way a scanned letter may lose its letterhead
  half the letter    only the second half of the lines
Baselines: always the most common type | the file name (a cheat: real uploads may have any name) | a title rule (first line looks like the title).
"""
import json
import sys
from collections import Counter
from pathlib import Path

from gegenprobe import metrics
from gegenprobe.doctype import DocumentTypeClassifier, text_of

TITLES = {"discharge": "Hospital discharge letter", "clinic_note": "Clinic note", "lab_report": "Laboratory report",
          "medicine_list": "Medicine list", "referral": "Referral letter", "follow_up": "Follow-up note"}
final = "--final" in sys.argv
if "--split" in sys.argv:
    test_split = sys.argv[sys.argv.index("--split") + 1]
else:
    test_split = "test" if final else "tune"


def letters(split):
    out = []
    for f in sorted(Path("data/key").glob("P*.json")):
        k = json.loads(f.read_text())
        if k["split"] == split:
            for d in k["documents"]:
                path = Path("data/corpus") / k["patient"] / d["file"]
                out.append({"file": d["file"], "type": d["type"], "ext": path.suffix[1:], "text": text_of(path)})
    return out


train, test = letters("train"), letters(test_split)
clf = DocumentTypeClassifier().fit([d["text"] for d in train], [d["type"] for d in train])
print(f"train: {len(train)} letters from the train patients {dict(Counter(d['type'] for d in train))}\ntest ({test_split}): {len(test)} letters")


def no_title(text):
    for phrase in TITLES.values():
        text = text.replace(phrase, "").replace(phrase.lower(), "")
    return text


def half(text):
    lines = text.splitlines()
    return "\n".join(lines[len(lines) // 2:])


gold = [d["type"] for d in test]
majority = Counter(d["type"] for d in train).most_common(1)[0][0]
file_rule = lambda d: next((t for t in TYPES_ORDER if t in d["file"]), "clinic_note")
TYPES_ORDER = ["discharge", "lab_report", "medicine_list", "undated_list", "referral", "follow_up", "clinic_note"]
title_rule = lambda text: next((t for t, p in TITLES.items() if p.lower() in text.lower()[:60]), "clinic_note")


def report(name, predicted):
    ok = [float(g == p) for g, p in zip(gold, predicted)]
    low, high = metrics.bootstrap_ci(ok)
    print(f"  {name:34}{sum(ok) / len(ok):.3f} [{low:.3f}, {high:.3f}]  ({int(sum(ok))}/{len(ok)})")
    return predicted


print("\naccuracy (95% range)")
report("always the most common type", [majority] * len(test))
report("file name rule (a cheat)", [{"undated_list": "medicine_list"}.get(file_rule(d), file_rule(d)) for d in test])
report("title rule (first 60 characters)", [title_rule(d["text"]) for d in test])
report("Naive Bayes, full text", clf.predict([d["text"] for d in test]))
report("Naive Bayes, title removed", clf.predict([no_title(d["text"]) for d in test]))
wrong = report("Naive Bayes, half the letter", clf.predict([half(d["text"]) for d in test]))
print("\nNaive Bayes, full text, accuracy by file format:")
full = clf.predict([d["text"] for d in test])
for ext in sorted({d["ext"] for d in test}):
    idx = [i for i, d in enumerate(test) if d["ext"] == ext]
    print(f"  {ext:6}{sum(full[i] == gold[i] for i in idx)}/{len(idx)}")
print("\nmistakes with the title removed (true -> said):", dict(Counter((g, p) for g, p in zip(gold, clf.predict([no_title(d["text"]) for d in test])) if g != p)))
json.dump({"split": test_split, "n_train": len(train), "n_test": len(test)}, open(f"runs/doctype_eval_{test_split}.json", "w"))
