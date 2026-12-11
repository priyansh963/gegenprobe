"""Write data/corpus/Pxx/ (what the system reads) and data/key/Pxx.json (what it never reads)."""

import json
from collections import Counter
from pathlib import Path

from gegenprobe.letters import write_corpus
from gegenprobe.loading import load_document

ROOT = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    (ROOT / "key").mkdir(parents=True, exist_ok=True)
    totals, plants_by_type, missing, statements = Counter(), Counter(), [], 0
    for path in sorted((ROOT / "truth").glob("P*.json")):
        sheet = json.loads(path.read_text())
        folder = ROOT / "corpus" / sheet["id"]
        documents, plants = write_corpus(sheet, folder)
        key = {"patient": sheet["id"], "split": sheet["split"], "documents": documents, "plants": plants}
        (ROOT / "key" / path.name).write_text(json.dumps(key, indent=2) + "\n")
        for document in documents:
            totals[document["file"].rsplit(".", 1)[1]] += 1
            text = " ".join(p.text for p in load_document(folder / document["file"]))
            statements += len(document["statements"])
            missing += [(document["file"], s["text"]) for s in document["statements"] if s["text"] not in text]
        plants_by_type.update(p["type"] for p in plants)
    print("documents:", sum(totals.values()), dict(totals))
    print("statements in key:", statements, "| not found by the loader:", len(missing))
    for item in missing[:5]:
        print("  ", item)
    print("planted pairs:", dict(plants_by_type))


if __name__ == "__main__":
    main()
