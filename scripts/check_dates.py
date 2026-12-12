"""Score the date reader against the answer key: every letter's date and every patient's birth date.

    python scripts/check_dates.py
"""
import json
from collections import Counter
from pathlib import Path

from gegenprobe import docmeta
from gegenprobe.loading import load_document

total = right = dob_right = dob_total = 0
how = Counter()
how_right = Counter()
wrong = []
for key_path in sorted(Path("data/key").glob("P*.json")):
    key = json.loads(key_path.read_text())
    texts = {d["file"]: "\n".join(p.text for p in load_document(Path("data/corpus") / key["patient"] / d["file"]))
             for d in key["documents"]}
    found = docmeta.resolve_patient(texts)
    born = json.loads(Path(f"data/truth/{key['patient']}.json").read_text())["born"]
    for d in key["documents"]:
        got = found[d["file"]]
        if d.get("date"):
            total += 1
            how[got["how"]] += 1
            good = got["date"] == d["date"]
            right += good
            how_right[got["how"]] += good
            if not good:
                wrong.append((d["file"], d["date"], got["date"], got["how"]))
        if got["dob"]:
            dob_total += 1
            dob_right += got["dob"] == born
print(f"letter dates right: {right}/{total}")
for name, n in how.most_common():
    print(f"  {name:48} {how_right[name]}/{n}")
for item in wrong[:15]:
    print("  wrong:", item)
print(f"birth dates right: {dob_right}/{dob_total}")
