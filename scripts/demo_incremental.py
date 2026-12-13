"""Show that adding one letter does not rebuild anything.

Adds the tune letters one by one to a fresh store and a BM25 index, two ways:
  incremental: index only the new passages          rebuild: index every passage again
and checks (1) earlier passage ids never change, (2) both ways give the same search results,
(3) the same file twice adds nothing, (4) an altered copy is added and flagged. Uses a temporary database. No model needed.
Usage: python scripts/demo_incremental.py
"""
import json
import tempfile
import time
from pathlib import Path

from gegenprobe.bm25 import BM25
from gegenprobe.store import Store

files = []
for key_file in sorted(Path("data/key").glob("P*.json")):
    key = json.loads(key_file.read_text())
    if key["split"] == "tune":
        files += [(Path("data/corpus") / key["patient"] / d["file"], d["origin"]) for d in key["documents"]]
QUERIES = ["clopidogrel 75 mg", "high blood pressure", "allergic to aspirin", "referral", "colon polyp", "haemoglobin"]

store = Store(Path(tempfile.mkdtemp()) / "demo.db")
live = BM25()
indexed, earlier, inc_ms, reb_ms, flags = 0, {}, [], [], []
for path, origin in files:
    result = store.add(path, origin)
    rows = store.passages()
    if result.similar:
        flags.append((path.name, result.similar))
    start = time.perf_counter()
    for pid, p in rows[indexed:]:                       # only the passages that are new
        live.add(pid, f"{p.heading} {p.text}")
    inc_ms.append((time.perf_counter() - start) * 1000)
    indexed = len(rows)
    start = time.perf_counter()
    rebuilt = BM25()
    for pid, p in rows:                                 # everything again
        rebuilt.add(pid, f"{p.heading} {p.text}")
    reb_ms.append((time.perf_counter() - start) * 1000)
    assert all(earlier.get(pid, text) == text for pid, text in ((pid, p.text) for pid, p in rows)), "an earlier passage changed"
    earlier.update({pid: p.text for pid, p in rows})
    assert all(live.search(q, 5) == rebuilt.search(q, 5) for q in QUERIES), "incremental and rebuilt search differ"

print(f"{len(files)} letters added one by one, {indexed} passages in the end")
print("earlier passage ids and texts never changed; incremental search equals rebuilt search for every query after every add")
print(f"time to index one new letter:  incremental {sum(inc_ms) / len(inc_ms):.2f} ms on average (last one {inc_ms[-1]:.2f} ms);"
      f"  rebuild {sum(reb_ms) / len(reb_ms):.2f} ms on average (last one {reb_ms[-1]:.2f} ms)")
again = store.add(*files[0])
print(f"same file added again: added={again.added}, passages still {len(store.passages())}")
print(f"letters flagged as near copies of an earlier one while adding: {flags if flags else 'none'}")

# an altered copy of a real letter: one number changed
source, origin = next(f for f in files if f[0].suffix == ".txt" and f[0].name.startswith("P01"))
text = source.read_text()
if text:
    import re
    altered = Path(tempfile.mkdtemp()) / "altered_copy.txt"
    altered.write_text(re.sub(r"\d+", lambda m: str(int(m.group()) + 1), text, count=1))
    result = store.add(altered, "member")
    print(f"altered copy of {source.name}: added={result.added}, flag={result.similar}")
