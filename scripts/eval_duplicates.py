"""Test near-copy detection on copies of the TUNE letters. Labels are known by construction.

Usage: python scripts/eval_duplicates.py          (no model needed; takes about a minute)
Cases (made by script, seed 11): format change, one word changed, one line removed, paragraphs reordered, one number changed,
two numbers changed, two different letters of the same patient, letters of two patients. A separate 'blind spot' group
inserts one 'not': the meaning flips but the shingles barely move, so it is reported apart and not in the accuracy.
Baselines: byte-identical text only; exact Jaccard (no MinHash). Writes runs/duplicates_eval.json.
"""
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from gegenprobe import duplicates as d
from gegenprobe import metrics
from gegenprobe.loading import load_document

rng = random.Random(11)
PER_TYPE = 30

# ---- the tune letters
letters, short = {}, {}
for key_file in sorted(Path("data/key").glob("P*.json")):
    key = json.loads(key_file.read_text())
    if key["split"] != "tune":
        continue
    for doc in key["documents"]:
        text = "\n".join(p.text for p in load_document(Path("data/corpus") / key["patient"] / doc["file"]))
        short[(key["patient"], doc["file"])] = text            # every letter, short lab reports too
        if len(text.split()) >= 40:
            letters[(key["patient"], doc["file"])] = text      # only these are used to make the changed copies
names = sorted(letters)
all_names = sorted(short)
print(f"{len(all_names)} tune letters from {len({p for p, _ in all_names})} patients ({len(names)} are 40 words or longer and get changed copies)")

NUM = re.compile(r"\d+(?:[.,]\d+)*")


def other_number(token: str) -> str:
    return str(int(token) * 2 + 1) if token.isdigit() else token[:-1] + str((int(token[-1]) + 3) % 10) if token[-1].isdigit() else token + "9"


def change_numbers(text, how_many):
    spans = [m for m in NUM.finditer(text)]
    if len(spans) < how_many:
        return None
    out = text
    for m in sorted(rng.sample(spans, how_many), key=lambda m: -m.start()):
        out = out[:m.start()] + other_number(m.group()) + out[m.end():]
    return out if d.numbers(out) != d.numbers(text) else None


def change_word(text):
    words = [m for m in re.finditer(r"[A-Za-z]{5,}", text)]
    if len(words) < 3:
        return None
    m, donor = rng.choice(words), rng.choice(words).group()
    return text[:m.start()] + donor + text[m.end():] if donor != m.group() else None


def remove_line(text):
    lines = text.split("\n")
    candidates = [i for i, l in enumerate(lines) if l.strip() and not NUM.search(l)]
    if len(candidates) < 3:
        return None
    del lines[rng.choice(candidates)]
    return "\n".join(lines)


def reorder(text):
    parts = text.split("\n")
    if len(parts) < 4:
        return None
    rng.shuffle(parts)
    return "\n".join(parts)


def reformat(text):
    """Another program's layout of the same words: other case, spaces, blank lines between lines."""
    return "\n\n".join("  " + l.strip().upper() + "  " for l in text.split("\n") if l.strip())


def insert_not(text):
    words = list(re.finditer(r"[A-Za-z]{4,}", text))
    if not words:
        return None
    m = rng.choice(words)
    return text[:m.start()] + "not " + text[m.start():]


cases = []                                    # (group, label, text_a, text_b)
for group, make, label in (("format change", reformat, "near_copy"), ("one word changed", change_word, "near_copy"),
                           ("one line removed", remove_line, "near_copy"), ("paragraphs reordered", reorder, "near_copy"),
                           ("one number changed", lambda t: change_numbers(t, 1), "altered_numbers"),
                           ("two numbers changed", lambda t: change_numbers(t, 2), "altered_numbers"),
                           ("blind spot: 'not' inserted", insert_not, "near_copy")):
    made = 0
    for name in rng.sample(names, len(names)):
        new = make(letters[name])
        if new is not None:
            cases.append((group, label, letters[name], new))
            made += 1
        if made == PER_TYPE:
            break
same = [(a, b) for a in all_names for b in all_names if a < b and a[0] == b[0]]
cross = [(a, b) for a in all_names for b in all_names if a < b and a[0] != b[0]]
lab = [(a, b) for a, b in cross if "lab" in a[1] and "lab" in b[1]]
for a, b in rng.sample(same, 60):
    cases.append(("different letter, same patient", "different", short[a], short[b]))
for a, b in rng.sample(cross, 30):
    cases.append(("different letter, other patient", "different", short[a], short[b]))
for a, b in rng.sample(lab, min(30, len(lab))):
    cases.append(("lab reports of two patients", "different", short[a], short[b]))
print(f"{len(cases)} cases:", dict(Counter(c[0] for c in cases)))

# ---- score with three methods
methods = {
    "bytes identical only": lambda a, b: "near_copy" if a == b else "different",
    "exact Jaccard (whole text)": lambda a, b: d.compare(a, b, exact=True),
    "MinHash 128 (whole text)": lambda a, b: d.compare(a, b),
    "MinHash 128, per line": lambda a, b: d.compare(a, b, by_line=True),
    "MinHash 128, per line, numbers masked": lambda a, b: d.compare(a, b, by_line=True, mask_numbers=True),
}
MAIN = "MinHash 128, per line"
scored = [c for c in cases if not c[0].startswith("blind spot")]
right = {m: [float(f(a, b) == label) for _, label, a, b in scored] for m, f in methods.items()}
groups = list(dict.fromkeys(c[0] for c in cases))
print(f"\n{'group':36}{'n':>4}" + "".join(f"{m[:24]:>26}" for m in methods))
summary = {}
for g in groups:
    rows = [(label, a, b) for gg, label, a, b in cases if gg == g]
    line = f"{g:36}{len(rows):4d}"
    summary[g] = {"n": len(rows)}
    for m, f in methods.items():
        acc = mean(float(f(a, b) == label) for label, a, b in rows)
        summary[g][m] = acc
        line += f"{acc:26.3f}"
    print(line)
print("\nOverall accuracy without the blind spot (95% range):")
for m in methods:
    low, high = metrics.bootstrap_ci(right[m])
    summary[m] = {"accuracy": mean(right[m]), "range": [low, high]}
    print(f"  {m:28}{mean(right[m]):.3f}  [{low:.3f} to {high:.3f}]")
for a_name, b_name in (("MinHash 128 (whole text)", "exact Jaccard (whole text)"), ("MinHash 128, per line", "MinHash 128 (whole text)"),
                       ("MinHash 128, per line, numbers masked", "MinHash 128, per line")):
    diff, low, high = metrics.paired_difference(right[a_name], right[b_name])
    print(f"  {a_name} minus {b_name}: {diff:+.3f}  [{low:+.3f} to {high:+.3f}]")

print("\nWhat MinHash says about the blind spot ('not' inserted, truth: the meaning changed):",
      dict(Counter(d.compare(a, b, by_line=True) for g, _, a, b in cases if g.startswith("blind spot"))))
print("\nMistakes of the per-line MinHash (first 12):")
shown = 0
for g, label, a, b in scored:
    got = d.compare(a, b, by_line=True)
    if got != label and shown < 12:
        sim, _ = d.scores(a, b, by_line=True)
        print(f"  {g:34} truth {label:16} got {got:16} similarity {sim:.2f}")
        shown += 1

# ---- how many hashes? (prefixes of one 512-hash signature are the same as smaller signatures)
SWEEP = [16, 32, 64, 128, 256, 512]
sample = rng.sample(scored, 150)
sigs, errors = {}, defaultdict(list)
for _, _, a, b in sample:
    ja = d.jaccard(d.shingles(a), d.shingles(b))
    sa, sb = (sigs.setdefault(t, d.signature(d.shingles(t), 512)) for t in (a, b))
    for h in SWEEP:
        errors[h].append(abs(d.estimate(sa[:h], sb[:h]) - ja))
print("\nHow many hashes? error of the MinHash estimate against the true Jaccard (150 pairs)")
print(f"{'hashes':>8}{'mean error':>12}{'worst':>8}")
for h in SWEEP:
    print(f"{h:8d}{mean(errors[h]):12.3f}{max(errors[h]):8.3f}")
summary["hash sweep"] = {h: {"mean_error": mean(errors[h]), "worst": max(errors[h])} for h in SWEEP}

# ---- threshold
sims = [(d.scores(a, b, by_line=True), label) for _, label, a, b in scored]
print("\nThreshold sweep for the per-line MinHash 128 (the default 0.8 was fixed before looking; other values are for the report only):")
for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    acc = mean(float(d.classify(s, n, t) == label) for (s, n), label in sims)
    print(f"  threshold {t:.2f}: accuracy {acc:.3f}")

# ---- speed
pairs = [(a, b) for _, _, a, b in rng.sample(scored, 60)]
for name, f in (("exact Jaccard", lambda a, b: d.compare(a, b, exact=True)), ("MinHash 128", lambda a, b: d.compare(a, b, by_line=True))):
    start = time.perf_counter()
    for a, b in pairs:
        f(a, b)
    summary[f"ms per comparison, {name}"] = (time.perf_counter() - start) / len(pairs) * 1000
    print(f"{name}: {summary[f'ms per comparison, {name}']:.2f} ms per comparison (signatures made from scratch each time)")
json.dump(summary, open("runs/duplicates_eval.json", "w"), indent=1)
